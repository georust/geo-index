If the download link is dead, find the most recent download link here: https://github.com/microsoft/USBuildingFootprints

```
wget https://usbuildingdata.blob.core.windows.net/usbuildings-v2/Utah.geojson.zip
pip install -U geopandas pyogrio
python generate_data.py
```

## Rust query cursors

Run the self-contained Criterion benchmark with

```sh
cargo bench --bench query_cursors -- --warm-up-time 1 --measurement-time 2 --sample-size 30
```

Each tree contains the same 256 × 256 grid of points with default node sizes.
Construction happens outside the timed loop. The selective box matches 16 points.
All other queries match 65,536. The first-hit measurement includes constructing
the cursor, calling `next()` once, and dropping it.

Criterion time estimates on an Apple M4 Pro with rustc 1.98.1, release profile.
The baseline ran the same eager workloads at `e6efbb0`. The item cursor results below are from `e0d140f`.

| Query | Baseline Vec | Branch Vec | Cursor collected | First hit and drop |
| --- | ---: | ---: | ---: | ---: |
| R-tree box, whole tree | 73.1 µs | 70.9 µs | 184 µs | 37.5 ns |
| R-tree box, selective | 163 ns | 181 ns | 221 ns | 58.7 ns |
| KD-tree range | 82.4 µs | 87.2 µs | 183 µs | 9.86 ns |
| KD-tree radius | 93.8 µs | 99.1 µs | 178 µs | 9.43 ns |
| R-tree neighbors, unbounded | 2.08 ms | 2.21 ms | 2.23 ms | 513 ns |

On this grid, collecting a whole-tree box, range, or radius cursor costs
1.8–2.6× the branch's bulk query. Those three eager APIs retain their bulk loops.
Neighbor searches share the cursor's priority queue traversal. Both full-result
neighbor paths measured about 6–7% slower than the baseline.

## Borrowed slice queries

The following measurements use the same grid and machine. Each of the first
four timings produces an owned `Vec<u32>`. The slice cursor appends each batch
with `Indices::extend_vec`. The buffered cursor fills a reusable 64-ID buffer
and appends each batch to the vector. The last column measures obtaining the first borrowed
slice and dropping the cursor, including setup.

```sh
cargo bench --bench query_cursors -- slice_queries --warm-up-time 0.5 --measurement-time 1 --sample-size 20 --noplot
```

| Query | Hits | Bulk Vec | Item cursor to Vec | Slice cursor to Vec | 64-ID buffer to Vec | First slice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-tree box | 65,536 | 75.6 µs | 181 µs | 3.12 µs | 19.3 µs | 10.6 ns |
| R-tree box | 16,384 | 20.6 µs | 51 µs | 11.7 µs | 8.12 µs | 22.9 ns |
| R-tree box | 16 | 191 ns | 240 ns | 57.1 ns | 64.9 ns | 17.6 ns |
| KD-tree range | 65,536 | 84.2 µs | 175 µs | 63.7 µs | 64 µs | 10.2 ns |
| KD-tree range | 16,384 | 22.1 µs | 45.9 µs | 20.9 µs | 21.2 µs | 25.7 ns |
| KD-tree range | 16 | 326 ns | 472 ns | 484 ns | 380 ns | 38.2 ns |
| KD-tree radius | 65,536 | 95.1 µs | 180 µs | 66.6 µs | 63.8 µs | 10.7 ns |
| KD-tree radius | 12,853 | 22.1 µs | 43.8 µs | 22.7 µs | 22.6 µs | 18.9 ns |
| R-tree, 4,096 tiny boxes | 46,214 total | 1.121 ms | 1.700 ms | 1.097 ms | 0.922 ms | — |

The many-tiny-boxes row times the full set of queries described below, producing
one vector per query.

A box containing the R-tree root returns one borrowed slice. In that case,
materializing the vector costs one allocation and a copy of the packed IDs.
The quarter-grid box exercises both contained subtrees and partially covered
leaves. KD-tree range and radius queries check leaf coordinates before yielding
a run. Internal pivots can yield singleton batches. Nearest-neighbor queries
yield IDs in distance order, which can interleave leaves.

## Many tiny R-tree queries

This workload indexes 65,536 boxes of size 0.25 × 0.25 on the 256 × 256 grid.
Each iteration searches 4,096 distinct locations in a deterministic permuted
order. Equal numbers of query windows have side lengths 0.25 (in a gap), 0.125,
2, and 5. There are 1,024 misses and 46,214 hits. Each timed iteration sums the IDs
or produces one owned vector per query. Tree construction, query generation,
and scratch allocation happen outside the timed loops. Before timing, every
buffer size is checked against the eager query for all 4,096 windows.

```sh
cargo bench --bench query_cursors -- 'slice_queries/box_|tiny_(collect|boxes)/' --sample-size 30 --measurement-time 2 --warm-up-time 0.6 --noplot
```

| Consumer | Nonempty deliveries | Sum IDs | Collect a Vec per query | Collect before traversal change |
| --- | ---: | ---: | ---: | ---: |
| Bulk Vec | 3,072 | 1.140 ms | 1.121 ms | 1.004 ms |
| Item cursor | 46,214 | 1.227 ms | 1.700 ms | — |
| Borrowed slices | 14,598 | 0.558 ms | 1.097 ms | — |
| 1-ID buffer | 46,214 | 0.953 ms | 1.462 ms | 1.997 ms |
| 4-ID buffer | 13,085 | 0.794 ms | 1.281 ms | 1.871 ms |
| 8-ID buffer | 8,071 | 0.826 ms | 1.154 ms | 1.781 ms |
| 12-ID buffer | 5,063 | 0.773 ms | 1.021 ms | 1.646 ms |
| 16-ID buffer | 5,060 | 0.773 ms | 0.990 ms | 1.834 ms |
| 24-ID buffer | 4,063 | 0.761 ms | 0.931 ms | 1.677 ms |
| 32-ID buffer | 4,060 | 0.749 ms | 0.934 ms | 1.564 ms |
| 36-ID buffer | 3,072 | 0.759 ms | 0.908 ms | 1.597 ms |
| 64-ID buffer | 3,072 | 0.784 ms | 0.922 ms | 1.565 ms |

Both sweeps used the same workload and machine. The before column used the
slice traversal from `47f3c40` with the expanded benchmark harness.
The optimized R-tree cursor scans contiguous sibling boxes, evaluates all four
intersection comparisons together, and uses stack depth to find the child
level boundary. KD-tree rows above retain their earlier measurements.

At most 36 boxes match one window in this fixture. Capacities 36 and 64 both
deliver every nonempty query in one batch. Below 36, some queries require
multiple batches and their output vectors can grow repeatedly.

As a control, reserving the known maximum of 36 output IDs on the first hit took 0.893 ms with a 4-ID buffer and 0.846 ms with a 64-ID buffer. These controls use fixture-specific knowledge. The main table grows the output vector on demand.

Criterion estimated 0.895–0.921 ms for 36 IDs and 0.900–0.954 ms for 64 IDs (95% intervals).
