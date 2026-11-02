# Three-way attention forward benchmark

Status: passed (11/11 shapes)

| Case | B | H | N | D | Unfused ms | Fused ms | Flash ms | Unfused / Fused | Unfused / Flash | Fused / Flash | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| length_39 | 1 | 8 | 39 | 32 | 10.5595 | 8.1235 | 0.4764 | 1.300x | 22.165x | 17.051x | passed |
| length_64 | 1 | 8 | 64 | 32 | 11.2923 | 8.9624 | 0.5083 | 1.260x | 22.216x | 17.633x | passed |
| length_128 | 1 | 8 | 128 | 32 | 15.3999 | 12.0053 | 0.6090 | 1.283x | 25.288x | 19.714x | passed |
| length_256 | 1 | 8 | 256 | 32 | 36.1370 | 27.6087 | 0.8122 | 1.309x | 44.493x | 33.993x | passed |
| length_512 | 1 | 8 | 512 | 32 | 122.8875 | 92.1675 | 1.2250 | 1.333x | 100.316x | 75.239x | passed |
| length_1024 | 1 | 8 | 1024 | 32 | 515.5404 | 404.5580 | 2.1348 | 1.274x | 241.491x | 189.505x | passed |
| batch_128_length_39 | 128 | 8 | 39 | 32 | 122.0597 | 97.2202 | 6.5335 | 1.255x | 18.682x | 14.880x | passed |
| batch_128_length_64 | 128 | 8 | 64 | 32 | 307.8062 | 246.4551 | 11.5859 | 1.249x | 26.567x | 21.272x | passed |
| batch_128_length_128 | 128 | 8 | 128 | 32 | 1118.8104 | 904.7639 | 24.9886 | 1.237x | 44.773x | 36.207x | passed |
| batch_128_length_256 | 128 | 8 | 256 | 32 | 4107.5746 | 3285.7519 | 52.4424 | 1.250x | 78.325x | 62.654x | passed |
| batch_128_length_512 | 128 | 8 | 512 | 32 | 15345.5271 | 12107.2975 | 100.5854 | 1.267x | 152.562x | 120.368x | passed |

Times include allocation, CPU/GPU transfers, masking and output merging. They are not isolated kernel times or full-training speedups. Compare length trends only within the same batch size.

Raw reports: [B=1](batch_1/results/results.json), [B=128](batch_128/results/results.json).
