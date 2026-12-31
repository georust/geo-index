use criterion::{criterion_group, criterion_main, Criterion};
use geo_index::rtree::{sort::HilbertSort, RTreeBuilder, RTreeIndex};
use geo_index::QueryBatches;
use std::hint::black_box;

fn box_search(c: &mut Criterion) {
    let mut builder = RTreeBuilder::new(256 * 256);
    for y in 0..256 {
        for x in 0..256 {
            let (x, y) = (f64::from(x), f64::from(y));
            builder.add(x, y, x + 0.25, y + 0.25);
        }
    }
    let tree = builder.finish::<HilbertSort>();

    // Permute grid positions so successive queries visit different parts of the tree.
    let windows: Vec<_> = (0..4096_u32)
        .map(|i| {
            let pos = (i * 40503 + 17) & 65535;
            let x = f64::from(pos & 255);
            let y = f64::from(pos >> 8);
            match i % 4 {
                0 => [x + 0.5, y + 0.5, x + 0.75, y + 0.75],
                1 => [x, y, x + 0.125, y + 0.125],
                2 => [x, y, x + 2., y + 2.],
                _ => [x, y, x + 5., y + 5.],
            }
        })
        .collect();

    let mut group = c.benchmark_group("box_search");
    group.bench_function("4096_small_windows", |b| {
        b.iter(|| {
            for &[x, y, right, top] in &windows {
                black_box(tree.search(x, y, right, top));
            }
        })
    });
    for (name, lo, hi) in [("quarter_grid", 61., 188.), ("whole_grid", 0., 256.)] {
        group.bench_function(name, |b| b.iter(|| black_box(&tree).search(lo, lo, hi, hi)));
    }
    group.bench_function("quarter_grid_first_batch", |b| {
        b.iter(|| {
            let mut cursor = black_box(&tree).search_batches(61., 61., 188., 188.);
            black_box(cursor.next_batch().unwrap());
        })
    });
    group.bench_function("quarter_grid_count", |b| {
        b.iter(|| {
            let mut cursor = black_box(&tree).search_batches(61., 61., 188., 188.);
            let mut count = 0;
            while let Some(batch) = cursor.next_batch() {
                count += black_box(batch).len();
            }
            count
        })
    });
    group.finish();
}

criterion_group!(benches, box_search);
criterion_main!(benches);
