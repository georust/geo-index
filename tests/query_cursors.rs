use std::cell::Cell;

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
            check_resume(rt.search_iter(lo, lo, hi, hi), rt.search(lo, lo, hi, hi));
            check_resume(kd.range_iter(lo, lo, hi, hi), kd.range(lo, lo, hi, hi));
            check_resume(kd.within_iter(50, 50, hi), kd.within(50, 50, hi));
        }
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
    check_resume(tree.range_iter(-1, -1, 1, 1), vec![]);
    check_resume(tree.within_iter(0, 0, 1), vec![]);
    assert!(tree.range(-1, -1, 1, 1).is_empty());
    assert!(tree.within(0, 0, 1).is_empty());
}
