use std::cell::Cell;

use geo_index::indices::Indices;
use geo_index::kdtree::{KDTreeBuilder, KDTreeIndex, KDTreeRef};
use geo_index::rtree::{sort::HilbertSort, NeighborsOptions, RTreeBuilder, RTreeIndex, RTreeRef};

#[test]
fn resume_across_nodes_and_leaves() {
    for node_size in [2, 16, 256] {
        let mut kd = KDTreeBuilder::new_with_node_size(193, node_size);
        let mut rt = RTreeBuilder::new_with_node_size(193, node_size);
        for i in 0..193 {
            let x = i * 31 % 193;
            let y = i * 73 % 193;
            kd.add(x, y);
            rt.add(x, y, x, y);
        }
        let kd_buf = kd.finish().into_inner();
        let rt_buf = rt.finish::<HilbertSort>().into_inner();
        let kd = KDTreeRef::<i32>::try_new(&kd_buf).unwrap();
        let rt = RTreeRef::<i32>::try_new(&rt_buf).unwrap();
        for (lo, hi) in [(0, 192), (36, 100), (192, 192), (200, 201)] {
            // Scan the packed leaves independently of the shared node traversal.
            let expected: Vec<_> = rt
                .boxes()
                .chunks_exact(4)
                .take(rt.num_items() as usize)
                .enumerate()
                .filter(|(_, b)| b[0] <= hi && b[1] <= hi && b[2] >= lo && b[3] >= lo)
                .map(|(i, _)| rt.indices().get(i) as u32)
                .collect();
            assert_eq!(rt.search(lo, lo, hi, hi), expected);
            check_batches(rt.search_slices(lo, lo, hi, hi), expected.clone());
            check_batches(kd.range_slices(lo, lo, hi, hi), kd.range(lo, lo, hi, hi));
            check_batches(kd.within_slices(50, 50, hi), kd.within(50, 50, hi));
            check_resume(rt.search_iter(lo, lo, hi, hi), expected);
            check_resume(kd.range_iter(lo, lo, hi, hi), kd.range(lo, lo, hi, hi));
            check_resume(kd.within_iter(50, 50, hi), kd.within(50, 50, hi));
        }
    }
}

fn check_batches<'a>(batches: impl Iterator<Item = Indices<'a>>, expected: Vec<u32>) {
    let mut actual = Vec::new();
    for batch in batches {
        assert!(!batch.is_empty());
        batch.extend_vec(&mut actual);
    }
    assert_eq!(actual, expected);
}

#[test]
fn slice_search_clips_the_last_subtree_at_each_level() {
    // Fanout three leaves an incomplete right edge and enough levels to spill
    // the inline stack. These windows mix contained and partial subtrees.
    let n = 20_003;
    let mut builder = RTreeBuilder::new_with_node_size(n, 3);
    for i in 0..n {
        builder.add(i, 0, i, 1);
    }
    let tree = builder.finish::<HilbertSort>();
    for lo in [1, n / 3, n - 243, n - 2, n] {
        check_batches(tree.search_slices(lo, 0, n, 1), tree.search(lo, 0, n, 1));
    }
}

#[test]
fn partial_leaves_yield_only_contiguous_hits() {
    let mut rt = RTreeBuilder::new(7);
    let mut kd = KDTreeBuilder::new(7);
    for x in [5_i32, 0, 1, 5, 0, 5, 1] {
        // The query touches the right edge of the rectangles at x=0.
        rt.add(x, 0, x + 1, 1);
        kd.add(x, 0);
    }
    let rt = rt.finish::<HilbertSort>();
    let kd = kd.finish();
    let expected = [vec![1, 2], vec![4], vec![6]];
    let unpack = |batch: Indices<'_>| {
        let mut ids = Vec::new();
        batch.extend_vec(&mut ids);
        ids
    };
    assert_eq!(
        rt.search_slices(1, 0, 1, 1).map(unpack).collect::<Vec<_>>(),
        expected
    );
    assert_eq!(
        kd.range_slices(0, 0, 1, 1).map(unpack).collect::<Vec<_>>(),
        expected
    );
    assert_eq!(
        kd.within_slices(0, 0, 1).map(unpack).collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn contained_rtree_yields_one_borrowed_slice_in_both_index_widths() {
    for n in [1, 123, 65537] {
        let mut builder = RTreeBuilder::new(n);
        for i in 0..n {
            builder.add(i, i, i, i);
        }
        let tree = builder.finish::<HilbertSort>();
        let mut batches = tree.search_slices(0, 0, n, n);
        let batch = batches.next().unwrap();
        assert_eq!(batch.len(), n as usize);
        match (tree.indices(), batch) {
            (Indices::U16(ids), Indices::U16(hit)) => assert_eq!(ids.as_ptr(), hit.as_ptr()),
            (Indices::U32(ids), Indices::U32(hit)) => assert_eq!(ids.as_ptr(), hit.as_ptr()),
            _ => panic!("slice width differs from tree storage"),
        }
        assert_eq!(batches.next(), None);
    }
}

fn check_resume(mut cursor: impl Iterator<Item = u32>, expected: Vec<u32>) {
    let mut ids: Vec<_> = cursor.by_ref().take(3).collect();
    ids.extend(&mut cursor);
    assert_eq!(ids, expected);
    assert_eq!(cursor.next(), None);
    assert_eq!(cursor.next(), None);
}

#[test]
fn dropping_neighbor_cursor_stops_callbacks() {
    let mut builder = RTreeBuilder::new_with_node_size(256, 4);
    for x in 0..256 {
        builder.add(x, 0, x, 0);
    }
    let tree = builder.finish::<HilbertSort>();
    let calls = Cell::new(0);
    let mut cursor = tree.neighbors_with_callbacks_iter(
        NeighborsOptions::all(),
        |bbox| bbox[0],
        |_, bbox| {
            calls.set(calls.get() + 1);
            Some(bbox[0])
        },
    );
    assert_eq!(calls.get(), 0);
    assert_eq!(cursor.next(), Some((0, 0)));
    let seen = calls.get();
    assert!((1..256).contains(&seen));
    drop(cursor);
    assert_eq!(calls.get(), seen);
}

#[cfg(feature = "use-geo_0_31")]
#[test]
fn geometry_cursor_resumes_through_ties_at_distance_limit() {
    use geo_0_31::{Geometry, Point};
    use geo_index::rtree::distance::{EuclideanDistance, SliceGeometryAccessor};

    let mut builder = RTreeBuilder::new_with_node_size(4, 2);
    let geometries: Vec<_> = [0., 1., -1., 5.]
        .into_iter()
        .map(|x| {
            builder.add(x, 0., x, 0.);
            Geometry::Point(Point::new(x, 0.))
        })
        .collect();
    let tree = builder.finish::<HilbertSort>();
    let accessor = SliceGeometryAccessor::new(&geometries);
    let mut cursor = tree.neighbors_geometry_iter(
        &geometries[0],
        NeighborsOptions::k(2)
            .max_distance(1.)
            .include_tie_breakers(true),
        &EuclideanDistance,
        &accessor,
    );
    assert_eq!(cursor.next(), Some((0, 0.)));
    let mut ties: Vec<_> = cursor.collect();
    ties.sort_by_key(|&(index, _)| index);
    assert_eq!(ties, [(1, 1.), (2, 1.)]);
}

#[test]
fn empty_serialized_kdtree_has_no_hits() {
    let mut builder = KDTreeBuilder::new(1);
    builder.add(0_i32, 0);
    let mut buffer = builder.finish().into_inner();
    // An empty KDBush buffer consists of the header with a zero item count.
    buffer.truncate(8);
    buffer[4..8].copy_from_slice(&0_u32.to_ne_bytes());
    let tree = KDTreeRef::<i32>::try_new(&buffer).unwrap();
    check_batches(tree.range_slices(-1, -1, 1, 1), vec![]);
    check_batches(tree.within_slices(0, 0, 1), vec![]);
    check_resume(tree.range_iter(-1, -1, 1, 1), vec![]);
    check_resume(tree.within_iter(0, 0, 1), vec![]);
    assert!(tree.range(-1, -1, 1, 1).is_empty());
    assert!(tree.within(0, 0, 1).is_empty());
}

#[test]
fn buffered_indices_join_split_widen_and_stop_without_read_ahead() {
    use geo_index::indices::IndexSliceIterator;
    let runs = [
        Indices::U16(&[65535]),
        Indices::U32(&[100000, 2, 3, 4, 5, 6]),
        Indices::U16(&[]),
        Indices::U16(&[7]),
    ];

    let visited = Cell::new(0);
    let mut storage = [0; 3];
    let mut cursor = runs
        .into_iter()
        .inspect(|_| visited.set(visited.get() + 1))
        .buffered(&mut storage);
    assert_eq!(visited.get(), 0);
    assert_eq!(cursor.next_batch(), Some(&[65535, 100000, 2][..]));
    assert_eq!(visited.get(), 2);
    assert_eq!(cursor.next_batch(), Some(&[3, 4, 5][..]));
    assert_eq!(visited.get(), 2);
    assert_eq!(cursor.next_batch(), Some(&[6, 7][..]));
    assert_eq!(cursor.next_batch(), None);
    assert_eq!(cursor.next_batch(), None);

    let mut single = [0; 1];
    let mut cursor = runs.into_iter().buffered(&mut single);
    for id in [65535, 100000, 2, 3, 4, 5, 6, 7] {
        assert_eq!(cursor.next_batch(), Some(&[id][..]));
    }
    assert_eq!(cursor.next_batch(), None);
}

#[test]
#[should_panic(expected = "index batch buffer must be nonempty")]
fn buffered_indices_reject_empty_buffer() {
    use geo_index::indices::IndexSliceIterator;
    let _ = std::iter::empty::<Indices<'_>>().buffered(&mut []);
}
