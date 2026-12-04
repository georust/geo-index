use criterion::{
    criterion_group, criterion_main, measurement::WallTime, BenchmarkGroup, Criterion,
};
use geo_index::indices::Indices;
use geo_index::kdtree::{KDTreeBuilder, KDTreeIndex};
use geo_index::rtree::{sort::HilbertSort, RTreeBuilder, RTreeIndex};
use std::hint::black_box;

fn compare_slices<'a, I: Iterator<Item = u32>, S: Iterator<Item = Indices<'a>>>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    bulk: impl Fn() -> Vec<u32>,
    items: impl Fn() -> I,
    slices: impl Fn() -> S,
) {
    group.bench_function(format!("{name}/bulk"), |b| b.iter(&bulk));
    group.bench_function(format!("{name}/items"), |b| {
        b.iter(|| items().collect::<Vec<_>>())
    });
    group.bench_function(format!("{name}/slices"), |b| {
        b.iter(|| {
            let mut out = Vec::new();
            for batch in slices() {
                batch.extend_vec(&mut out);
            }
            out
        })
    });
    group.bench_function(format!("{name}/first_slice"), |b| {
        b.iter(|| slices().next())
    });
}

fn queries(c: &mut Criterion) {
    let side = 256;
    let mut kd = KDTreeBuilder::new(side * side);
    let mut rt = RTreeBuilder::new(side * side);
    for i in 0..side * side {
        let x = (i % side) as f64;
        let y = (i / side) as f64;
        kd.add(x, y);
        rt.add(x, y, x, y);
    }
    let kd = kd.finish();
    let rt = rt.finish::<HilbertSort>();
    let mut group = c.benchmark_group("queries");
    group.bench_function("search_all/vec", |b| {
        b.iter(|| black_box(&rt).search(0., 0., 255., 255.))
    });
    group.bench_function("search_all/collect", |b| {
        b.iter(|| {
            black_box(&rt)
                .search_iter(0., 0., 255., 255.)
                .collect::<Vec<_>>()
        })
    });
    group.bench_function("search_all/first", |b| {
        b.iter(|| black_box(&rt).search_iter(0., 0., 255., 255.).next())
    });
    group.bench_function("search_selective/vec", |b| {
        b.iter(|| black_box(&rt).search(100., 100., 103., 103.))
    });
    group.bench_function("search_selective/collect", |b| {
        b.iter(|| {
            black_box(&rt)
                .search_iter(100., 100., 103., 103.)
                .collect::<Vec<_>>()
        })
    });
    group.bench_function("search_selective/first", |b| {
        b.iter(|| black_box(&rt).search_iter(100., 100., 103., 103.).next())
    });
    group.bench_function("range_all/vec", |b| {
        b.iter(|| black_box(&kd).range(0., 0., 255., 255.))
    });
    group.bench_function("range_all/collect", |b| {
        b.iter(|| {
            black_box(&kd)
                .range_iter(0., 0., 255., 255.)
                .collect::<Vec<_>>()
        })
    });
    group.bench_function("range_all/first", |b| {
        b.iter(|| black_box(&kd).range_iter(0., 0., 255., 255.).next())
    });
    group.bench_function("within_all/vec", |b| {
        b.iter(|| black_box(&kd).within(128., 128., 256.))
    });
    group.bench_function("within_all/collect", |b| {
        b.iter(|| {
            black_box(&kd)
                .within_iter(128., 128., 256.)
                .collect::<Vec<_>>()
        })
    });
    group.bench_function("within_all/first", |b| {
        b.iter(|| black_box(&kd).within_iter(128., 128., 256.).next())
    });
    group.bench_function("neighbors_all/vec", |b| {
        b.iter(|| black_box(&rt).neighbors(128., 128., None, None))
    });
    group.bench_function("neighbors_all/collect", |b| {
        b.iter(|| {
            black_box(&rt)
                .neighbors_iter(128., 128., None, None)
                .collect::<Vec<_>>()
        })
    });
    group.bench_function("neighbors_all/first", |b| {
        b.iter(|| black_box(&rt).neighbors_iter(128., 128., None, None).next())
    });
    group.finish();

    let mut group = c.benchmark_group("slice_queries");
    for (name, lo, hi) in [
        ("all", 0., 255.),
        ("partial", 61., 188.),
        ("small", 100., 103.),
    ] {
        compare_slices(
            &mut group,
            &format!("box_{name}"),
            || black_box(&rt).search(lo, lo, hi, hi),
            || black_box(&rt).search_iter(lo, lo, hi, hi),
            || black_box(&rt).search_slices(lo, lo, hi, hi),
        );
        compare_slices(
            &mut group,
            &format!("range_{name}"),
            || black_box(&kd).range(lo, lo, hi, hi),
            || black_box(&kd).range_iter(lo, lo, hi, hi),
            || black_box(&kd).range_slices(lo, lo, hi, hi),
        );
    }
    for (name, r) in [("all", 256.), ("partial", 64.)] {
        compare_slices(
            &mut group,
            &format!("radius_{name}"),
            || black_box(&kd).within(128., 128., r),
            || black_box(&kd).within_iter(128., 128., r),
            || black_box(&kd).within_slices(128., 128., r),
        );
    }
    group.finish();
}

criterion_group!(benches, queries);
criterion_main!(benches);
