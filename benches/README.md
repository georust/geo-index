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
The baseline ran the same eager workloads at `e6efbb0`.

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
