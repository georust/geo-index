use criterion::{criterion_group, criterion_main, Criterion};
use geo_index::{
    kdtree::{KDTreeBuilder, KDTreeIndex},
    rtree::{sort::HilbertSort, RTreeBuilder, RTreeIndex},
    QueryBatches,
};
use std::hint::black_box;

fn collect(mut query: impl QueryBatches<Item = u32>) -> Vec<u32> {
    let mut out = Vec::new();
    while let Some(ids) = query.next_batch() {
        out.extend_from_slice(ids);
    }
    out
}

fn queries(c: &mut Criterion) {
    let mut builder = RTreeBuilder::new(65536);
    for y in 0..256 {
        for x in 0..256 {
            let (x, y) = (f64::from(x), f64::from(y));
            builder.add(x, y, x + 0.25, y + 0.25);
        }
    }
    let tree = builder.finish::<HilbertSort>();
    let queries: Vec<_> = (0..4096_u32)
        .map(|i| {
            let pos = i.wrapping_mul(40503).wrapping_add(17) & 65535;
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
    let mut group = c.benchmark_group("small_windows");
    group.bench_function("eager", |b| {
        b.iter(|| {
            for &[x, y, r, t] in &queries {
                black_box(tree.search(x, y, r, t));
            }
        })
    });
    for size in [1, 16, 32, 36, 64] {
        group.bench_function(format!("collect_{size}"), |b| {
            b.iter(|| {
                for &[x, y, r, t] in &queries {
                    black_box(collect(tree.search_batches(x, y, r, t).as_chunks(size)));
                }
            })
        });
        group.bench_function(format!("sum_{size}"), |b| {
            b.iter(|| {
                let mut sum = 0_u64;
                for &[x, y, r, t] in &queries {
                    let mut query = tree.search_batches(x, y, r, t).as_chunks(size);
                    while let Some(ids) = query.next_batch() {
                        sum += ids.iter().copied().map(u64::from).sum::<u64>();
                    }
                }
                sum
            })
        });
    }
    group.finish();
    let mut kd = KDTreeBuilder::new(256 * 256);
    for y in 0..256 {
        for x in 0..256 {
            kd.add(f64::from(x), f64::from(y));
        }
    }
    let kd = kd.finish();
    let mut group = c.benchmark_group("whole_grid");
    for size in [1, 16, 36, 64] {
        group.bench_function(format!("box_collect_{size}"), |b| {
            b.iter(|| collect(tree.search_batches(0., 0., 256., 256.).as_chunks(size)))
        });
        group.bench_function(format!("box_first_{size}"), |b| {
            b.iter(|| {
                let mut query = tree.search_batches(0., 0., 256., 256.).as_chunks(size);
                black_box(query.next_batch().unwrap());
            })
        });
        group.bench_function(format!("range_collect_{size}"), |b| {
            b.iter(|| collect(kd.range_batches(0., 0., 256., 256.).as_chunks(size)))
        });
        group.bench_function(format!("radius_collect_{size}"), |b| {
            b.iter(|| collect(kd.within_batches(128., 128., 256.).as_chunks(size)))
        });
    }
    group.finish();

    // A smaller packed tree stores 16-bit IDs, so even a contained root
    // exercises widening into the cursor's scratch buffer.
    let mut builder = RTreeBuilder::new(8192);
    for x in 0..8192 {
        builder.add(x, 0, x, 0);
    }
    let small_tree = builder.finish::<HilbertSort>();
    c.bench_function("packed_u16/whole_tree_36", |b| {
        b.iter(|| collect(small_tree.search_batches(0, 0, 8191, 0).as_chunks(36)))
    });
}
criterion_group!(benches, queries);
criterion_main!(benches);
