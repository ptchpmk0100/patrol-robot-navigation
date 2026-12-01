# risk_planner against Nav2 baseline on the development worlds

10 worlds. Worlds where every repeat passed: Nav2 baseline 9, risk_planner 8. Worlds where the baseline passed everything and risk_planner did not: 1 (1 of them only through failed starts or aborts). risk_planner failures: 2 failed, 1 failed starts, 0 aborts; collisions 0.

Mission time ratio (median of runs, own over baseline, per world): median 1.007, worst 1.073; worlds above the 1.2 limit: 0. Worst clearance: baseline 0.031 m, own 0.044 m. Median path ratio: baseline 1.013, own 1.020.

| seed | baseline | risk_planner | time ratio | clearance base | clearance own | path ratio base | path ratio own | note |
|---|---|---|---|---|---|---|---|---|
| 17873 | 5/5 | 5/5 | 1.012 | 0.104 | 0.131 | 1.012 | 1.019 |  |
| 41426 | 5/5 | 5/5 | 1.002 | 0.055 | 0.156 | 1.022 | 1.030 |  |
| 58387 | 5/5 | 5/5 | 1.008 | 0.061 | 0.064 | 1.014 | 1.020 |  |
| 62200 | 5/5 | 5/5 | 1.007 | 0.132 | 0.109 | 1.067 | 1.073 |  |
| 64337 | 5/5 | 5/5 | 1.001 | 0.226 | 0.197 | 1.004 | 1.009 |  |
| 79121 | 5/5 | 5/5 | 1.004 | 0.159 | 0.123 | 0.967 | 0.975 |  |
| 82537 | 5/5 | 5/5 | 1.002 | 0.236 | 0.248 | 1.007 | 1.013 |  |
| 86671 | 5/5 | 4/5 | 1.012 | 0.052 | 0.099 | 1.007 | 1.020 | REGRESSION (harness only) |
| 87813 | 2/5 | 3/5 | 1.073 | 0.031 | 0.044 | 1.014 | 1.030 |  |
| 93293 | 5/5 | 5/5 | 1.007 | 0.106 | 0.154 | 1.045 | 1.055 |  |
