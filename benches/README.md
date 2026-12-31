If the download link is dead, find the most recent download link here: https://github.com/microsoft/USBuildingFootprints

```
wget https://usbuildingdata.blob.core.windows.net/usbuildings-v2/Utah.geojson.zip
pip install -U geopandas pyogrio
python generate_data.py
```

## Batch size for incremental queries

Run `cargo bench --bench query_cursors -- --sample-size 20 --warm-up-time 0.3 --measurement-time 1 --noplot`.
The small-window workload queries 4,096 permuted locations on a grid of 65,536 boxes. It
includes 1,024 misses and 46,214 total hits. The largest window matches 36 boxes.
Collecting starts with an empty output vector for each query. The grid uses 32-bit IDs.
The hybrid cursor borrows contiguous runs and combines fragmented results in reusable storage.

| Workload at size 36 | Fixed batches, shared scratch | Hybrid batches, cursor-owned scratch |
|---|---:|---:|
| Sum IDs across 4,096 small windows | 1.457 ms | 1.448 ms |
| Collect one Vec per small window | 1.499 ms | 1.518 ms |
| Collect all 65,536 R-tree IDs into one Vec | 20.46 µs | 4.10 µs |
| Obtain the first whole-tree batch and drop the cursor | 41.66 ns (36 IDs) | 42.15 ns (65,536 IDs) |

These are local Criterion point estimates on a Ryzen 9 5900X with rustc 1.98.0.
The fixed-batch baseline is commit `bda04e5` and the hybrid measurements in this table are from `0c4a175`. The whole-tree hybrid query serves
all IDs in one borrowed slice at minimums of 16, 36, and 64. On the small windows,
collecting took 1.631 ms at 16 and 1.505 ms at 64. Both 36 and 64 deliver every
nonempty small window in one batch on this fixture. Smaller minimums can return
control earlier when a cursor has to gather scattered hits or compute distances.

During API selection on the same upstream base, emitting individual IDs took
1.011 ms to sum the small windows and 1.417 ms to collect them. Borrowing contiguous
runs took 1.284 ms and 1.684 ms, respectively, and delivered 14,598 runs. A whole-tree
query can expose a single borrowed run, which took 4.07 µs to collect. Ranked results
also carry computed distances, so their storage cannot be borrowed from the tree.

## Packed 16-bit query results

Run `cargo bench --bench query_cursors -- packed_u16 --sample-size 30 --warm-up-time 0.4 --measurement-time 1.2 --noplot`.
The fixture is a 128 × 64 Hilbert-sorted R-tree of points. A whole-tree search
returns 8,192 IDs. A two-row strip returns 256 IDs in the same order as eager search.
The table compares the previous cursor at `0c4a175` with the native-width cursor
using the same queries, consumers, and Criterion settings on the Ryzen 9 5900X.

| Consumer, minimum 36 | Widen inside the cursor | Return native-width Indices |
|---|---:|---:|
| Obtain first whole-tree batch | 45.4 ns (36 IDs) | 46.3 ns (8,192 IDs) |
| Sum whole-tree IDs into a u64 | 2.140 µs | 0.918 µs |
| Collect whole tree into a Vec<u32> | 2.368 µs | 0.519 µs |
| Sum strip IDs into a u64 | 2.270 µs | 1.981 µs |
| Collect strip into a Vec<u32> | 2.367 µs | 2.108 µs |

With a minimum of 8,192, both cursors deliver the whole tree in one batch.
Obtaining that batch took 494 ns with widening and 46.3 ns with direct borrowing.
Collecting into an owned Vec<u32> took 0.946 µs and 0.531 µs respectively.
The native-width consumer calls `Indices::extend_vec`, which widens directly into
the destination. Applications that only scan IDs can match on `Indices::U16`
and `Indices::U32` once per batch.

On the separate 32-bit fixture at a minimum of 36, collecting 4,096 small windows
took 1.461 ms with native-width batches versus 1.520 ms previously. Collecting
the whole tree took 4.21 µs versus 4.09 µs. Both versions already borrowed
contiguous 32-bit runs directly.

## Eager and streaming queries with per-match work

The Vec-returning methods use eager traversal. The `*_batches` methods let
callers process results incrementally in the same order. These benchmarks look
up each insertion ID in a separate array of boxes and sum their squared
diagonals. KD-tree points use the corresponding box as their payload.

| Query and hit count | Eager Vec, then process IDs | Process batches directly |
|---|---:|---:|
| R-tree quarter-grid box, 16,384 | 20.04 µs | 19.61 µs |
| KD-tree radius, 13 | 647 ns | 797 ns |
| KD-tree whole-grid radius, 65,536 | 187.01 µs | 154.30 µs |

Times include result allocation for the eager API. Each entry is the median of
three Criterion estimates on a Ryzen 9 5900X with rustc 1.98.0.

```sh
RAYON_NUM_THREADS=1 taskset -c 4 cargo bench --locked --bench query_cursors -- '^diagonal/' --warm-up-time 0.2 --measurement-time 0.6 --sample-size 25 --noplot
```

## Experiment collecting Vec-returning queries through the batch cursor

At `85ed675`, the public Vec-returning methods collected batches internally. The following measurements compare that experiment with eager traversal. They include
output allocation and collection. The baseline is `4011816`, immediately before
these methods started consuming the default batch cursor. Both revisions used
the same Criterion harness, release profile, Ryzen 9 5900X, and rustc 1.98.0.
Run the comparison workloads with the command below.

```sh
cargo bench --locked --bench query_cursors -- 'vec_queries/|small_windows/eager$' --warm-up-time 0.4 --measurement-time 1.2 --sample-size 30 --noplot
```

| Query | Previous Vec implementation | Vec via cursor | Elapsed time change |
|---|---:|---:|---:|
| R-tree box, 4,096 small windows | 1.108 ms | 1.514 ms | +36.6% |
| R-tree box, whole grid | 4.082 µs | 4.019 µs | -1.5% |
| R-tree box, quarter grid | 4.974 µs | 9 µs | +80.9% |
| R-tree box, 16 hits | 132.1 ns | 103.5 ns | -21.7% |
| R-tree box, whole 16-bit grid | 490.6 ns | 515.5 ns | +5.1% |
| R-tree box, 16-bit strip | 1.047 µs | 1.502 µs | +43.4% |
| KD-tree range, whole grid | 136.2 µs | 117.6 µs | -13.6% |
| KD-tree range, quarter grid | 37.41 µs | 35.78 µs | -4.4% |
| KD-tree range, 16 hits | 380.3 ns | 383.8 ns | +0.9% |
| KD-tree radius, whole grid | 128.2 µs | 104.8 µs | -18.3% |
| KD-tree radius, 13 hits | 617.2 ns | 771.9 ns | +25.1% |
| R-tree nearest, 8 IDs | 1.797 µs | 1.839 µs | +2.3% |
| R-tree nearest, all IDs | 3.662 ms | 3.507 ms | -4.2% |
| R-tree ranked callbacks, 8 pairs | 1.85 µs | 1.812 µs | -2.1% |
| R-tree ranked callbacks, all pairs | 3.721 ms | 3.569 ms | -4.1% |

The main grid has 65,536 items. The packed 16-bit grid has 8,192 and its two-row
strip matches 256. The quarter-grid box query covers 16,384 items across both full
and partial subtrees. The whole-grid box query still copies one contiguous run
directly into the result. The nearest-neighbor benchmarks use squared Euclidean
distance and return 8 or 65,536 results. Percentages compare Criterion point
estimates. Negative values mean less elapsed time.

## Profiling the shared R-tree box cursor

These are median Criterion point estimates from three release runs on the Ryzen 9
5900X with rustc 1.98.0. Runs were pinned to the same CPU and rotated the order
of the three revisions. The Vec timings include allocation and copying.

| Public box search | Eager Vec (4011816) | Original shared cursor (85ed675) | Tuned shared cursor |
|---|---:|---:|---:|
| Quarter grid (16,384 hits) | 5.286 µs | 9.211 µs | 6.541 µs |
| 4,096 small windows | 1.136 ms | 1.513 ms | 1.071 ms |
| Whole grid | 4.017 µs | 4.200 µs | 4.035 µs |
| 16 hits | 122.5 ns | 103.0 ns | 95.2 ns |
| 16-bit strip | 1.061 µs | 1.417 µs | 1.216 µs |
| Whole 16-bit grid | 493.4 ns | 499.6 ns | 498.3 ns |

The quarter grid recovered 68% of the elapsed-time gap to the eager Vec search.
With the default minimum of 36, the 16,384 IDs arrived in 67 batches, down from
145. The number of IDs copied through scratch fell from 3,983 to 1,595. A
whole-tree query still borrows one packed slice. On the quarter grid, taking
only the first batch took 208.6 ns before tuning and 196.6 ns after.
Counting all the IDs by batch length took 6.95 µs and 4.83 µs, respectively.

Callgrind counted 108,073 instructions per eager quarter-grid search, 173,821
with the original cursor and 147,901 after tuning. Collection was enabled only
around 100 release-mode calls to `black_box(tree.search(61., 61., 188., 188.))`
on the prebuilt grid. Before tuning, the run iterator accounted for 53% of
instructions and batch assembly for another 18%, excluding their callees.
The cursor now groups neighboring covered subtrees into a single borrowed run,
descends once for adjacent partial subtrees, and tests up to 64 boundary leaves
at a time. It keeps one sibling range per possible ancestor (32 ranges).
At `f4b52d0` both interfaces used this traversal. The batch API retains it.

Run the same harness on each checkout. For the eager comparison copy
`benches/query_cursors.rs` from `85ed675` into the `4011816` benchmark checkout.
For the streaming comparison use the tuned revision's `benches/box_search.rs`
on both cursor revisions.

```sh
export RAYON_NUM_THREADS=1
taskset -c 4 cargo bench --locked --bench query_cursors -- 'vec_queries/box_|small_windows/eager$|whole_grid/box_first_36' --warm-up-time 0.3 --measurement-time 1 --sample-size 30 --noplot
taskset -c 4 cargo bench --locked --bench box_search -- 'quarter_grid_(first_batch|count)' --warm-up-time 0.3 --measurement-time 1 --sample-size 30 --noplot
```

## Choosing the R-tree box batch minimum

On the tuned cursor at `f4b52d0`, 36 is a useful default for callers that both
stream and collect. It was the smallest tested minimum to return all 3,072
nonempty small windows in one batch. Increasing it to 48 saved about 2 ns per
small-window collection and added 121 ns to the first quarter-grid batch.

| Minimum IDs | Small first | Small collect | Small windows complete in first batch | Quarter first | Quarter collect | Quarter batches |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 144 ns | 328 ns | 1,027 | 71 ns | 6.76 µs | 310 |
| 8 | 194 ns | 320 ns | 1,054 | 86 ns | 6.88 µs | 163 |
| 16 | 212 ns | 302 ns | 2,073 | 183 ns | 6.59 µs | 105 |
| 24 | 220 ns | 292 ns | 2,081 | 186 ns | 6.97 µs | 86 |
| 32 | 232 ns | 288 ns | 2,084 | 197 ns | 6.58 µs | 71 |
| 36 | 241 ns | 269 ns | 3,072 | 198 ns | 6.61 µs | 67 |
| 48 | 244 ns | 267 ns | 3,072 | 319 ns | 6.47 µs | 58 |
| 64 | 248 ns | 273 ns | 3,072 | 327 ns | 6.68 µs | 47 |
| 128 | 245 ns | 273 ns | 3,072 | 499 ns | 5.96 µs | 37 |

For early exit, `as_chunks(1)` delivered the first two quarter-grid IDs in
71 ns. For throughput, `as_chunks(128)` delivered 128 IDs in 499 ns and
collected the full quarter grid in 5.96 µs. Minimum 36 delivered 36 IDs in
198 ns and collected the same IDs in 6.61 µs. Quarter-grid collection varied
between runs (6.40–7.15 µs at 36 and 5.95–6.37 µs at 128).

The first-batch benchmark creates a cursor, calls `next_batch()` once and drops
the cursor. Collection creates a cursor and copies every batch into a fresh
`Vec<u32>`. Small-window timings are per-query means over 4,096 permuted
windows, including 1,024 misses, with at most 36 hits per window. The quarter
grid has 16,384 hits. Both workloads use 32-bit IDs. Each table entry is the
median of three Criterion point estimates on the Ryzen 9 5900X with rustc
1.98.0, pinned to CPU 4 with the size order varied between runs.

Changing the compiled default also changes the initial scratch reservation. A
separate release build for each candidate measured the same consumers without
an `as_chunks` override (median of three runs, 25 samples per run). With 128
compiled in, quarter-grid collection gained about 4% over 36 and time to the
first batch more than doubled. This supports keeping 36 as the default and
selecting a larger minimum for callers that usually drain large results.

| Compiled default | Small first | Small collect | Quarter first | Quarter collect |
|---:|---:|---:|---:|---:|
| 8 | 188 ns | 321 ns | 85 ns | 7.38 µs |
| 36 | 233 ns | 266 ns | 200 ns | 6.67 µs |
| 128 | 245 ns | 265 ns | 421 ns | 6.43 µs |

Run the nine-size `as_chunks` comparison with the following command.

```sh
RAYON_NUM_THREADS=1 taskset -c 4 cargo bench --locked --bench query_cursors -- '(small_windows|quarter_grid)/(first|collect)_[0-9]+$' --warm-up-time 0.25 --measurement-time 0.8 --sample-size 30 --noplot
```
