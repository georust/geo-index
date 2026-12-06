use criterion::{
    criterion_group, criterion_main, measurement::WallTime, BenchmarkGroup, Criterion,
};
use geo_index::indices::{IndexSliceIterator, Indices};
use geo_index::kdtree::{KDTreeBuilder, KDTreeIndex};
use geo_index::rtree::{sort::HilbertSort, RTreeBuilder, RTreeIndex};
use std::hint::black_box;

fn collect_buffered<'a>(runs: impl IndexSliceIterator<'a>, storage: &mut [u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut cursor = runs.buffered(storage);
    while let Some(ids) = cursor.next_batch() {
        out.extend_from_slice(ids);
    }
    out
}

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
    let mut storage = [0; 64];
    group.bench_function(format!("{name}/buffer_64"), |b| {
        b.iter(|| collect_buffered(slices(), &mut storage))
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

// A permutation supplies distinct query locations without timing a random generator.
fn tiny_boxes(c: &mut Criterion) {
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
    // Count deliveries separately so instrumentation stays outside the timed loops.
    let mut hits = 0;
    let mut borrowed_runs = 0;
    const CAPACITIES: [usize; 9] = [1, 4, 8, 12, 16, 24, 32, 36, 64];
    let mut batches = [0; CAPACITIES.len()];
    for &[x, y, r, t] in &queries {
        let expected = tree.search(x, y, r, t);
        assert!(tree.search_iter(x, y, r, t).eq(expected.iter().copied()));
        hits += expected.len();
        borrowed_runs += tree.search_slices(x, y, r, t).count();
        for (count, capacity) in batches.iter_mut().zip(CAPACITIES) {
            let mut storage = [0; 64];
            let mut cursor = tree
                .search_slices(x, y, r, t)
                .buffered(&mut storage[..capacity]);
            let mut remaining = expected.as_slice();
            while let Some(ids) = cursor.next_batch() {
                let (head, tail) = remaining.split_at(ids.len());
                assert_eq!(ids, head);
                remaining = tail;
                *count += 1;
            }
            assert!(remaining.is_empty());
        }
    }
    eprintln!("tiny_boxes: {hits} hits, {borrowed_runs} borrowed runs, {batches:?} batches for capacities {CAPACITIES:?}");
    let mut group = c.benchmark_group("tiny_boxes");
    group.throughput(criterion::Throughput::Elements(queries.len() as u64));
    group.bench_function("bulk", |b| {
        b.iter(|| {
            queries
                .iter()
                .map(|&[x, y, r, t]| {
                    tree.search(x, y, r, t)
                        .into_iter()
                        .map(u64::from)
                        .sum::<u64>()
                })
                .sum::<u64>()
        })
    });
    group.bench_function("items", |b| {
        b.iter(|| {
            queries
                .iter()
                .map(|&[x, y, r, t]| tree.search_iter(x, y, r, t).map(u64::from).sum::<u64>())
                .sum::<u64>()
        })
    });
    group.bench_function("slices", |b| {
        b.iter(|| {
            queries
                .iter()
                .map(|&[x, y, r, t]| {
                    tree.search_slices(x, y, r, t)
                        .map(|run| match run {
                            Indices::U32(ids) => ids.iter().copied().map(u64::from).sum::<u64>(),
                            Indices::U16(ids) => ids.iter().copied().map(u64::from).sum::<u64>(),
                        })
                        .sum::<u64>()
                })
                .sum::<u64>()
        })
    });
    for capacity in CAPACITIES {
        let mut storage = vec![0; capacity];
        group.bench_function(format!("buffer_{capacity}"), |b| {
            b.iter(|| {
                let mut sum = 0_u64;
                for &[x, y, r, t] in &queries {
                    let mut batches = tree.search_slices(x, y, r, t).buffered(&mut storage);
                    while let Some(ids) = batches.next_batch() {
                        sum += ids.iter().copied().map(u64::from).sum::<u64>();
                    }
                }
                sum
            })
        });
    }
    group.finish();

    let mut group = c.benchmark_group("tiny_collect");
    let mut compare = |name: &str, query: &mut dyn FnMut([f64; 4]) -> Vec<u32>| {
        group.bench_function(name, |b| {
            b.iter(|| {
                for &bounds in &queries {
                    black_box(query(bounds));
                }
            })
        });
    };
    compare("bulk", &mut |[x, y, r, t]| tree.search(x, y, r, t));
    compare("items", &mut |[x, y, r, t]| {
        tree.search_iter(x, y, r, t).collect()
    });
    compare("slices", &mut |[x, y, r, t]| {
        let mut out = Vec::new();
        for ids in tree.search_slices(x, y, r, t) {
            ids.extend_vec(&mut out);
        }
        out
    });
    for capacity in CAPACITIES {
        let mut storage = vec![0; capacity];
        compare(&format!("buffer_{capacity}"), &mut |[x, y, r, t]| {
            collect_buffered(tree.search_slices(x, y, r, t), &mut storage)
        });
    }
    // On this fixture every query has at most 36 hits. Reserve once on the
    // first hit to isolate the cost of growing the output across batches.
    compare("reserved_slices", &mut |[x, y, r, t]| {
        let mut runs = tree.search_slices(x, y, r, t);
        let Some(first) = runs.next() else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(36);
        first.extend_vec(&mut out);
        for run in runs {
            run.extend_vec(&mut out);
        }
        out
    });
    for capacity in [4, 16, 36, 64] {
        let mut storage = vec![0; capacity];
        compare(&format!("reserved_{capacity}"), &mut |[x, y, r, t]| {
            let mut cursor = tree.search_slices(x, y, r, t).buffered(&mut storage);
            let Some(first) = cursor.next_batch() else {
                return Vec::new();
            };
            let mut out = Vec::with_capacity(36);
            out.extend_from_slice(first);
            while let Some(batch) = cursor.next_batch() {
                out.extend_from_slice(batch);
            }
            out
        });
    }
    group.finish();
}

criterion_group!(benches, queries, tiny_boxes);
criterion_main!(benches);
