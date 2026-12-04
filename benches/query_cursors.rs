use criterion::{criterion_group, criterion_main, Criterion};
use geo_index::kdtree::{KDTreeBuilder, KDTreeIndex};
use geo_index::rtree::{sort::HilbertSort, RTreeBuilder, RTreeIndex};
use std::hint::black_box;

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
}

criterion_group!(benches, queries);
criterion_main!(benches);
