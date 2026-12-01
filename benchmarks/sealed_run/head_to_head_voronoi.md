# voronoi against Nav2 baseline on the development worlds

10 worlds. Worlds where every repeat passed: Nav2 baseline 9, voronoi 9. Worlds where the baseline passed everything and voronoi did not: 0 (0 of them only through failed starts or aborts). voronoi failures: 1 failed, 0 failed starts, 0 aborts; collisions 0.

Mission time ratio (median of runs, own over baseline, per world): median 1.151, worst 1.290; worlds above the 1.2 limit: 3. Worst clearance: baseline 0.031 m, own 0.017 m. Median path ratio: baseline 1.013, own 1.105.

| seed | baseline | voronoi | time ratio | clearance base | clearance own | path ratio base | path ratio own | note |
|---|---|---|---|---|---|---|---|---|
| 17873 | 5/5 | 5/5 | 1.242 | 0.104 | 0.057 | 1.012 | 1.126 | over limit |
| 41426 | 5/5 | 5/5 | 1.153 | 0.055 | 0.022 | 1.022 | 1.093 |  |
| 58387 | 5/5 | 5/5 | 1.085 | 0.061 | 0.064 | 1.014 | 1.067 |  |
| 62200 | 5/5 | 5/5 | 1.148 | 0.132 | 0.107 | 1.067 | 1.131 |  |
| 64337 | 5/5 | 5/5 | 1.248 | 0.226 | 0.017 | 1.004 | 1.116 | over limit |
| 79121 | 5/5 | 5/5 | 1.095 | 0.159 | 0.110 | 0.967 | 1.034 |  |
| 82537 | 5/5 | 5/5 | 1.290 | 0.236 | 0.089 | 1.007 | 1.177 | over limit |
| 86671 | 5/5 | 5/5 | 1.060 | 0.052 | 0.089 | 1.007 | 1.035 |  |
| 87813 | 2/5 | 4/5 | 1.092 | 0.031 | 0.042 | 1.014 | 1.081 |  |
| 93293 | 5/5 | 5/5 | 1.199 | 0.106 | 0.035 | 1.045 | 1.180 |  |
