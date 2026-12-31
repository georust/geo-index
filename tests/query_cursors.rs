use std::cell::Cell;

use geo_index::indices::Indices;
use geo_index::kdtree::{KDTreeBuilder, KDTreeIndex, KDTreeRef};
use geo_index::rtree::{sort::HilbertSort, NeighborsOptions, RTreeBuilder, RTreeIndex, RTreeRef};
use geo_index::QueryBatches;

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
            check_batches(rt.search_batches(lo, lo, hi, hi), expected);
            check_batches(kd.range_batches(lo, lo, hi, hi), kd.range(lo, lo, hi, hi));
            check_batches(kd.within_batches(50, 50, hi), kd.within(50, 50, hi));
        }
    }
}

fn check_batches(mut query: impl QueryBatches<Item = u32>, expected: Vec<u32>) {
    let mut remaining = expected.as_slice();
    for size in [1, 2, 36, 7].into_iter().cycle() {
        query = query.as_chunks(size);
        let Some(batch) = query.next_batch() else {
            break;
        };
        assert!(batch.len() >= size || batch.len() == remaining.len());
        let (head, tail) = remaining.split_at(batch.len());
        for (i, &id) in head.iter().enumerate() {
            assert_eq!(batch.get(i), id as usize);
        }
        remaining = tail;
    }
    assert!(remaining.is_empty());
    assert_eq!(query.next_batch(), None);
}

#[test]
fn batch_search_clips_the_last_subtree_at_each_level() {
    // These windows mix covered and partial subtrees on an incomplete right edge.
    let n = 20_003;
    let mut builder = RTreeBuilder::new_with_node_size(n, 3);
    for i in 0..n {
        builder.add(i, 0, i, 1);
    }
    let tree = builder.finish::<HilbertSort>();
    for lo in [1, n / 3, n - 243, n - 2, n] {
        check_batches(tree.search_batches(lo, 0, n, 1), tree.search(lo, 0, n, 1));
    }
}

#[test]
fn box_cursor_resumes_across_leaf_mask_boundaries() {
    // One partially covered parent in insertion order. Exercise a full mask,
    // its high bit alone, an empty mask, and a one-leaf tail.
    let mut builder = RTreeBuilder::new_with_node_size(193, 256);
    let mut expected = Vec::new();
    for i in 0..193 {
        let hit = i < 64 || i == 127 || i == 192;
        builder.add(0, u32::from(hit), 0, u32::from(hit));
        if hit {
            expected.push(i);
        }
    }
    let tree = builder.finish::<HilbertSort>();
    check_batches(tree.search_batches(0, 1, 0, 1), expected);
}

#[test]
fn whole_tree_batch_borrows_the_packed_ids() {
    for n in [8192, 65_536] {
        let mut builder = RTreeBuilder::new(n);
        for i in 0..n {
            builder.add(i, i, i, i);
        }
        let tree = builder.finish::<HilbertSort>();
        let mut query = tree.search_batches(0, 0, n, n);
        let batch = query.next_batch().unwrap();
        assert_eq!(batch.len(), n as usize);
        match (tree.indices(), batch) {
            (Indices::U16(ids), Indices::U16(batch)) => assert_eq!(batch.as_ptr(), ids.as_ptr()),
            (Indices::U32(ids), Indices::U32(batch)) => assert_eq!(batch.as_ptr(), ids.as_ptr()),
            _ => panic!("batch width differs from the tree"),
        }
        assert!(query.next_batch().is_none());
    }
}

#[test]
fn kd_leaf_lends_its_packed_u16_ids() {
    let mut builder = KDTreeBuilder::new_with_node_size(128, 128);
    for x in 0..128 {
        builder.add(x, 0);
    }
    let tree = builder.finish();
    let Indices::U16(ids) = tree.indices() else {
        panic!("expected packed u16 IDs")
    };
    let mut query = tree.range_batches(17, 0, 93, 0);
    let Some(Indices::U16(batch)) = query.next_batch() else {
        panic!("expected u16 batch")
    };
    assert_eq!(batch.len(), 77);
    assert_eq!(batch.as_ptr(), ids[17..].as_ptr());
    assert!(query.next_batch().is_none());
}

#[test]
fn dropping_neighbor_cursor_stops_callbacks() {
    let mut builder = RTreeBuilder::new_with_node_size(256, 4);
    for x in 0..256 {
        builder.add(x, 0, x, 0);
    }
    let tree = builder.finish::<HilbertSort>();
    let calls = Cell::new(0);
    let cursor = tree.neighbors_with_callbacks_batches(
        NeighborsOptions::all(),
        |bbox| bbox[0],
        |_, bbox| {
            calls.set(calls.get() + 1);
            Some(bbox[0])
        },
    );
    let mut cursor = cursor.as_chunks(1);
    assert_eq!(calls.get(), 0);
    assert_eq!(cursor.next_batch(), Some(&[(0, 0)][..]));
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
    let cursor = tree.neighbors_geometry_batches(
        &geometries[0],
        NeighborsOptions::k(2)
            .max_distance(1.)
            .include_tie_breakers(true),
        &EuclideanDistance,
        &accessor,
    );
    let mut cursor = cursor.as_chunks(1);
    assert_eq!(cursor.next_batch(), Some(&[(0, 0.)][..]));
    let mut cursor = cursor.as_chunks(2);
    let mut ties = cursor.next_batch().unwrap().to_vec();
    assert_eq!(cursor.next_batch(), None);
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
    check_batches(tree.range_batches(-1, -1, 1, 1), vec![]);
    check_batches(tree.within_batches(0, 0, 1), vec![]);
    assert!(tree.range(-1, -1, 1, 1).is_empty());
    assert!(tree.within(0, 0, 1).is_empty());
}

#[test]
fn radius_batches_at_numeric_limits() {
    let r = f64::from_bits(1);
    let mut builder = KDTreeBuilder::new(3);
    builder.add(r, 0.);
    builder.add(r, r);
    builder.add(0., 0.);
    let tree = builder.finish();
    check_batches(tree.within_batches(0., 0., r), vec![0, 2]);

    let mut builder = KDTreeBuilder::new(3);
    builder.add(0_u32, 0);
    builder.add(u32::MAX, 0);
    builder.add(u32::MAX, 1);
    let tree = builder.finish();
    check_batches(tree.within_batches(0, 0, u32::MAX), vec![0, 1]);
}

#[test]
#[should_panic(expected = "minimum batch size must be positive")]
fn zero_chunk_size() {
    let tree = RTreeBuilder::<i32>::new(0).finish::<HilbertSort>();
    let _ = tree.search_batches(0, 0, 1, 1).as_chunks(0);
}

#[test]
fn configured_chunks_resume_a_ranked_query() {
    let mut builder = RTreeBuilder::new(6);
    for x in 0..6 {
        builder.add(x, 0, x, 0);
    }
    let tree = builder.finish::<HilbertSort>();
    let query = tree.neighbors_with_callbacks_batches(
        NeighborsOptions::all(),
        |bbox| bbox[0],
        |_, bbox| Some(bbox[0]),
    );
    let mut query = query.as_chunks(1);
    assert_eq!(query.next_batch(), Some(&[(0, 0)][..]));
    let mut chunks = query.as_chunks(2);
    assert_eq!(chunks.next_batch(), Some(&[(1, 1), (2, 2)][..]));
    assert_eq!(chunks.next_batch(), Some(&[(3, 3), (4, 4)][..]));
    assert_eq!(chunks.next_batch(), Some(&[(5, 5)][..]));
    assert_eq!(chunks.next_batch(), None);
}

#[test]
fn ranked_batches_preserve_limits_and_order() {
    let mut builder = RTreeBuilder::new_with_node_size(17, 3);
    for x in (0..17).rev() {
        builder.add(x, 0, x, 0);
    }
    let tree = builder.finish::<HilbertSort>();
    for k in [None, Some(0), Some(7)] {
        check_batches(
            tree.neighbors_batches(0, 0, k, None),
            tree.neighbors(0, 0, k, None),
        );
    }
}
