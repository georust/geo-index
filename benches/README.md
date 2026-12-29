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
These timings use `next_batch` with scratch storage reused across queries. Collecting starts
with an empty output vector for each query. The `as_chunks(size)` adapter allocates its
scratch buffer once per cursor and reuses it for every chunk.

| IDs per batch | Nonempty batches across all small windows | Sum IDs | Collect one Vec per window | Collect whole R-tree |
|---:|---:|---:|---:|---:|
| 16 | 5,060 | 1.495 ms | 1.607 ms | 27.38 µs |
| 32 | 4,060 | 1.476 ms | 1.568 ms | — |
| 36 | 3,072 | 1.487 ms | 1.505 ms | 28.64 µs |
| 64 | 3,072 | 1.463 ms | 1.488 ms | 8.76 µs |

These are local Criterion point estimates on a Ryzen 9 5900X with rustc 1.98.0.
On this fixture, 36 IDs (144 bytes) cover every nonempty small window in one
delivery. A smaller buffer gives the caller control back after fewer hits.
The 64-ID buffer (256 bytes) also helps larger queries. The eager box search took
1.086 ms to collect the small windows and about 4 µs for the whole tree.

During API selection on the same upstream base, emitting individual IDs took
1.011 ms to sum the small windows and 1.417 ms to collect them. Borrowing contiguous
runs took 1.284 ms and 1.684 ms, respectively, and delivered 14,598 runs. A whole-tree
query can expose a single borrowed run, which took 4.07 µs to collect. Ranked results
also carry computed distances, so their storage cannot be borrowed from the tree.
