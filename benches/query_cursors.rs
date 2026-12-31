use criterion::{criterion_group, criterion_main, Criterion};
use geo_index::{
    indices::Indices,
    kdtree::{KDTreeBuilder, KDTreeIndex},
    rtree::{sort::HilbertSort, NeighborsOptions, RTreeBuilder, RTreeIndex},
    QueryBatches,
};
use std::hint::black_box;

const BOX_BATCH_SIZES: [usize; 9] = [1, 8, 16, 24, 32, 36, 48, 64, 128];

fn collect(mut query: impl QueryBatches<Item = u32>) -> Vec<u32> {
    let mut out = Vec::new();
    while let Some(ids) = query.next_batch() {
        ids.extend_vec(&mut out);
    }
    out
}

fn sum_ids(ids: Indices<'_>) -> u64 {
    match ids {
        Indices::U16(ids) => ids.iter().copied().map(u64::from).sum(),
        Indices::U32(ids) => ids.iter().copied().map(u64::from).sum(),
    }
}

// Payloads are keyed by insertion ID, including for the KD-tree of box corners.
fn diagonal_sum<I: Copy + Into<u32>>(bounds: &[[f64; 4]], ids: &[I]) -> f64 {
    ids.iter()
        .map(|&id| {
            let [x0, y0, x1, y1] = bounds[id.into() as usize];
            let dx = x1 - x0;
            let dy = y1 - y0;
            dx * dx + dy * dy
        })
        .sum()
}

fn benchmark_diagonals<Q: QueryBatches<Item = u32>>(
    c: &mut Criterion,
    name: &str,
    bounds: &[[f64; 4]],
    hits: usize,
    eager: impl Fn() -> Vec<u32>,
    stream: impl Fn() -> Q,
) {
    let eager_sum = || diagonal_sum(bounds, &eager());
    let stream_sum = || {
        let mut query = stream();
        let mut sum = 0.;
        while let Some(batch) = query.next_batch() {
            sum += match batch {
                Indices::U16(ids) => diagonal_sum(bounds, ids),
                Indices::U32(ids) => diagonal_sum(bounds, ids),
            };
        }
        sum
    };
    let expected = hits as f64 * (0.25 * 0.25 + 0.25 * 0.25);
    assert_eq!(eager_sum(), expected);
    assert_eq!(stream_sum(), expected);
    let mut group = c.benchmark_group(format!("diagonal/{name}"));
    group.bench_function("eager", |b| b.iter(eager_sum));
    group.bench_function("stream", |b| b.iter(stream_sum));
    group.finish();
}

fn queries(c: &mut Criterion) {
    let mut builder = RTreeBuilder::new(65536);
    let mut bounds = Vec::with_capacity(65536);
    for y in 0..256 {
        for x in 0..256 {
            let (x, y) = (f64::from(x), f64::from(y));
            bounds.push([x, y, x + 0.25, y + 0.25]);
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
    for size in BOX_BATCH_SIZES {
        group.bench_function(format!("first_{size}"), |b| {
            b.iter(|| {
                for &[x, y, r, t] in &queries {
                    let mut query = tree.search_batches(x, y, r, t).as_chunks(size);
                    black_box(query.next_batch());
                }
            })
        });
        group.bench_function(format!("collect_{size}"), |b| {
            b.iter(|| {
                for &[x, y, r, t] in &queries {
                    black_box(collect(tree.search_batches(x, y, r, t).as_chunks(size)));
                }
            })
        });
    }
    for size in [1, 16, 32, 36, 64] {
        group.bench_function(format!("sum_{size}"), |b| {
            b.iter(|| {
                let mut sum = 0_u64;
                for &[x, y, r, t] in &queries {
                    let mut query = tree.search_batches(x, y, r, t).as_chunks(size);
                    while let Some(ids) = query.next_batch() {
                        sum += sum_ids(ids);
                    }
                }
                sum
            })
        });
    }
    group.finish();
    let mut group = c.benchmark_group("quarter_grid");
    for size in BOX_BATCH_SIZES {
        let query = || tree.search_batches(61., 61., 188., 188.).as_chunks(size);
        group.bench_function(format!("first_{size}"), |b| {
            b.iter(|| {
                let mut cursor = query();
                black_box(cursor.next_batch());
            })
        });
        group.bench_function(format!("collect_{size}"), |b| b.iter(|| collect(query())));
    }
    group.finish();

    let mut kd = KDTreeBuilder::new(256 * 256);
    for y in 0..256 {
        for x in 0..256 {
            kd.add(f64::from(x), f64::from(y));
        }
    }
    let kd = kd.finish();
    let bounds = black_box(bounds.as_slice());
    benchmark_diagonals(
        c,
        "box_quarter",
        bounds,
        16384,
        || tree.search(61., 61., 188., 188.),
        || tree.search_batches(61., 61., 188., 188.),
    );
    for (name, radius, hits) in [("radius_small", 2., 13), ("radius_whole", 256., 65536)] {
        benchmark_diagonals(
            c,
            name,
            bounds,
            hits,
            || kd.within(128., 128., radius),
            || kd.within_batches(128., 128., radius),
        );
    }
    // Measure the public Vec-returning methods, including result allocation.
    let mut group = c.benchmark_group("vec_queries");
    for (name, lo, hi) in [
        ("whole", 0., 256.),
        ("quarter", 61., 188.),
        ("small", 100., 103.),
    ] {
        group.bench_function(format!("box_{name}"), |b| {
            b.iter(|| tree.search(lo, lo, hi, hi))
        });
        group.bench_function(format!("range_{name}"), |b| {
            b.iter(|| kd.range(lo, lo, hi, hi))
        });
    }
    for (name, r) in [("whole", 256.), ("small", 2.)] {
        group.bench_function(format!("radius_{name}"), |b| {
            b.iter(|| kd.within(128., 128., r))
        });
    }
    for (name, k) in [("eight", Some(8)), ("all", None)] {
        group.bench_function(format!("neighbors_{name}"), |b| {
            b.iter(|| tree.neighbors(128., 128., k, None))
        });
        let options = k.map_or_else(NeighborsOptions::all, NeighborsOptions::k);
        let distance = |[x0, y0, x1, y1]: [f64; 4]| {
            let dx = 128. - 128_f64.clamp(x0, x1);
            let dy = 128. - 128_f64.clamp(y0, y1);
            dx * dx + dy * dy
        };
        group.bench_function(format!("ranked_pairs_{name}"), |b| {
            b.iter(|| {
                tree.neighbors_with_callbacks(options, distance, |_, bounds| Some(distance(bounds)))
            })
        });
    }
    group.finish();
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

    // The whole grid yields one packed run. A horizontal strip intersects many leaves.
    let mut builder = RTreeBuilder::new(8192);
    for y in 0..64 {
        for x in 0..128 {
            builder.add(x, y, x, y);
        }
    }
    let small_tree = builder.finish::<HilbertSort>();
    c.bench_function("vec_queries/box_packed_u16_whole", |b| {
        b.iter(|| small_tree.search(0, 0, 127, 63))
    });
    c.bench_function("vec_queries/box_packed_u16_strip", |b| {
        b.iter(|| small_tree.search(0, 31, 127, 32))
    });
    let mut group = c.benchmark_group("packed_u16");
    for (name, lo, hi, minimum) in [
        ("whole", 0, 63, 36),
        ("whole_one_batch", 0, 63, 8192),
        ("strip", 31, 32, 36),
    ] {
        let query = || small_tree.search_batches(0, lo, 127, hi).as_chunks(minimum);
        let expected = small_tree.search(0, lo, 127, hi);
        assert_eq!(collect(query()), expected);
        group.bench_function(format!("{name}_first"), |b| {
            b.iter(|| {
                let mut q = query();
                black_box(q.next_batch().unwrap());
            })
        });
        group.bench_function(format!("{name}_sum"), |b| {
            b.iter(|| {
                let mut q = query();
                let mut total = 0u64;
                while let Some(ids) = q.next_batch() {
                    total += sum_ids(ids);
                }
                total
            })
        });
        group.bench_function(format!("{name}_collect_u32"), |b| {
            b.iter(|| collect(query()))
        });
    }
    group.finish();
}
criterion_group!(benches, queries);
criterion_main!(benches);
