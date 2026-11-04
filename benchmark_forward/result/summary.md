# Saved forward benchmark runs

CPU-to-CPU forward timings include allocation and transfers. Rows remain separate by run; no pooled speedup is claimed.

| Run | Run status | Case | Method | Median ms | Mean ms | Stddev ms | Peak GPU allocation MiB |
|---|---|---|---|---:|---:|---:|---:|
| 20261104T024712324811Z-aeec92 | passed | length_39 | unfused | 7.303413 | 7.407516 | 0.344388 |  |
| 20261104T024712324811Z-aeec92 | passed | length_39 | fused | 5.612272 | 5.861362 | 1.331033 |  |
| 20261104T024712324811Z-aeec92 | passed | length_39 | flash | 0.672619 | 0.687832 | 0.049091 |  |
| 20261104T024712324811Z-aeec92 | passed | length_64 | unfused | 7.442353 | 7.491747 | 0.169672 |  |
| 20261104T024712324811Z-aeec92 | passed | length_64 | fused | 5.760953 | 5.920571 | 0.416129 |  |
| 20261104T024712324811Z-aeec92 | passed | length_64 | flash | 0.731434 | 0.734301 | 0.016356 |  |
| 20261104T024712324811Z-aeec92 | passed | length_128 | unfused | 9.050573 | 9.110053 | 0.240905 |  |
| 20261104T024712324811Z-aeec92 | passed | length_128 | fused | 7.020906 | 7.165531 | 0.500545 |  |
| 20261104T024712324811Z-aeec92 | passed | length_128 | flash | 1.438743 | 1.448356 | 0.031514 |  |
| 20261104T024712324811Z-aeec92 | passed | length_256 | unfused | 22.896673 | 22.941828 | 0.793954 |  |
| 20261104T024712324811Z-aeec92 | passed | length_256 | fused | 18.612724 | 18.756284 | 0.567628 |  |
| 20261104T024712324811Z-aeec92 | passed | length_256 | flash | 3.750707 | 3.756804 | 0.026591 |  |
| 20261104T024712324811Z-aeec92 | passed | length_512 | unfused | 105.250674 | 107.347261 | 21.853424 |  |
| 20261104T024712324811Z-aeec92 | passed | length_512 | fused | 93.042423 | 97.695093 | 27.887787 |  |
| 20261104T024712324811Z-aeec92 | passed | length_512 | flash | 12.678849 | 12.601952 | 0.323889 |  |
| 20261104T024712324811Z-aeec92 | passed | length_1024 | unfused | 228.085587 | 754.652173 | 1985.985346 |  |
| 20261104T024712324811Z-aeec92 | passed | length_1024 | fused | 177.548816 | 501.138901 | 1590.288359 |  |
| 20261104T024712324811Z-aeec92 | passed | length_1024 | flash | 43.476904 | 43.874170 | 1.086832 |  |
| 20261104T031014477996Z-796e70 | invalidated | length_39 | unfused | 7.244600 | 15.653385 | 20.426592 |  |
| 20261104T031014477996Z-796e70 | invalidated | length_39 | fused | 5.565341 | 5.584427 | 0.057694 |  |
| 20261104T031014477996Z-796e70 | invalidated | length_39 | flash | 0.675294 | 0.673242 | 0.007152 |  |
| 20261104T031058891248Z-e1bc87 | passed | length_39 | unfused | 7.430096 | 20.745321 | 32.323587 | 0.139343 |
| 20261104T031058891248Z-e1bc87 | passed | length_39 | fused | 5.709592 | 5.742595 | 0.075287 | 0.139343 |
| 20261104T031058891248Z-e1bc87 | passed | length_39 | flash | 0.683434 | 0.685949 | 0.015902 | 0.154724 |
| 20261104T031329596798Z-1539e9 | passed | length_39 | unfused | 7.233475 | 7.302926 | 0.311074 | 0.139343 |
| 20261104T031329596798Z-1539e9 | passed | length_39 | fused | 5.694391 | 5.899158 | 0.495029 | 0.139343 |
| 20261104T031329596798Z-1539e9 | passed | length_39 | flash | 0.671704 | 0.705342 | 0.089947 | 0.154724 |
| 20261104T031329596798Z-1539e9 | passed | length_64 | unfused | 7.644877 | 7.749290 | 0.399952 | 0.375092 |
| 20261104T031329596798Z-1539e9 | passed | length_64 | fused | 5.999723 | 6.150473 | 0.485212 | 0.375092 |
| 20261104T031329596798Z-1539e9 | passed | length_64 | flash | 0.736559 | 0.800122 | 0.359068 | 0.253906 |
| 20261104T031329596798Z-1539e9 | passed | length_128 | unfused | 8.950734 | 9.092484 | 0.594032 | 1.500092 |
| 20261104T031329596798Z-1539e9 | passed | length_128 | fused | 6.972943 | 7.153110 | 0.425996 | 1.500092 |
| 20261104T031329596798Z-1539e9 | passed | length_128 | flash | 1.436403 | 1.443454 | 0.027711 | 0.507812 |
| 20261104T031329596798Z-1539e9 | passed | length_256 | unfused | 23.968353 | 24.498790 | 2.342462 | 6.000092 |
| 20261104T031329596798Z-1539e9 | passed | length_256 | fused | 19.522022 | 19.973094 | 1.781208 | 6.000092 |
| 20261104T031329596798Z-1539e9 | passed | length_256 | flash | 3.783626 | 3.835761 | 0.155174 | 1.015625 |
| 20261104T031329596798Z-1539e9 | passed | length_512 | unfused | 82.956068 | 84.724344 | 6.650107 | 24.000092 |
| 20261104T031329596798Z-1539e9 | passed | length_512 | fused | 71.325839 | 72.946714 | 9.128664 | 24.000092 |
| 20261104T031329596798Z-1539e9 | passed | length_512 | flash | 12.728215 | 13.494475 | 6.325633 | 2.031250 |
| 20261104T031329596798Z-1539e9 | passed | length_1024 | unfused | 903.526937 | 894.795559 | 117.852892 | 96.000092 |
| 20261104T031329596798Z-1539e9 | passed | length_1024 | fused | 707.012602 | 699.897906 | 98.094329 | 96.000092 |
| 20261104T031329596798Z-1539e9 | passed | length_1024 | flash | 43.190014 | 43.399148 | 0.636602 | 4.062500 |
| readiness-smoke | passed | length_39 | unfused | 7.604648 |  |  |  |
| readiness-smoke | passed | length_39 | fused | 5.922083 |  |  |  |
| readiness-smoke | passed | length_39 | flash | 0.690074 |  |  |  |
| readiness-smoke | passed | length_64 | unfused | 7.998675 |  |  |  |
| readiness-smoke | passed | length_64 | fused | 6.154910 |  |  |  |
| readiness-smoke | passed | length_64 | flash | 0.758965 |  |  |  |
| readiness-smoke | passed | length_128 | unfused | 9.061052 |  |  |  |
| readiness-smoke | passed | length_128 | fused | 7.035255 |  |  |  |
| readiness-smoke | passed | length_128 | flash | 1.438743 |  |  |  |
