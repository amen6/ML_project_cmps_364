# RQ1: nutrient levels predicted by M1 and its baselines

| Test set | Model | Trained with FNDDS | Seeds | Fat acc. | Fat macro-F1 | Sat. fat acc. | Sat. fat macro-F1 | Sugars acc. | Sugars macro-F1 | Salt acc. | Salt macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 Arab test dishes | M1 (R-GCN) | yes | 0, 1, 2 | 0.633 ± 0.033 | 0.545 ± 0.028 | 0.333 ± 0.033 | 0.339 ± 0.036 | 0.967 ± 0.000 | – | 0.367 ± 0.058 | 0.333 ± 0.086 |
| 30 Arab test dishes | M1 (R-GCN) | no | 0, 1, 2 | 0.311 ± 0.164 | 0.333 ± 0.060 | 0.244 ± 0.250 | 0.252 ± 0.188 | 0.978 ± 0.038 | – | 0.467 ± 0.100 | 0.336 ± 0.044 |
| 30 Arab test dishes | MLP (no graph) | yes | 0, 1, 2 | 0.511 ± 0.051 | 0.436 ± 0.035 | 0.356 ± 0.038 | 0.356 ± 0.034 | 1.000 ± 0.000 | – | 0.656 ± 0.084 | 0.420 ± 0.032 |
| 30 Arab test dishes | MLP (no graph) | no | 0, 1, 2 | 0.667 ± 0.200 | 0.520 ± 0.058 | 0.111 ± 0.077 | 0.126 ± 0.085 | 1.000 ± 0.000 | – | 0.678 ± 0.356 | 0.392 ± 0.141 |
| 30 Arab test dishes | Most frequent level | yes / no | – | 0.867 | 0.464 | 0.200 | 0.167 | 1.000 | – | 0.900 | 0.474 |
| 71 Arab training dishes (5-fold CV) | M1 (R-GCN) | yes | 0, 1, 2 | 0.615 ± 0.016 | 0.515 ± 0.028 | 0.490 ± 0.009 | 0.460 ± 0.011 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.431 ± 0.015 | 0.413 ± 0.014 |
| 71 Arab training dishes (5-fold CV) | MLP (no graph) | yes | 0, 1, 2 | 0.502 ± 0.059 | 0.400 ± 0.030 | 0.458 ± 0.009 | 0.439 ± 0.019 | 0.935 ± 0.032 | 0.689 ± 0.177 | 0.472 ± 0.032 | 0.397 ± 0.049 |
| 71 Arab training dishes (5-fold CV) | Most frequent level | yes | – | 0.718 | 0.279 | 0.484 | 0.218 | 0.935 | 0.483 | 0.615 | 0.254 |
| FNDDS test foods | M1 (R-GCN) | yes | 0, 1, 2 | 0.711 ± 0.003 | 0.663 ± 0.003 | 0.734 ± 0.004 | 0.717 ± 0.007 | 0.892 ± 0.003 | 0.762 ± 0.011 | 0.672 ± 0.012 | 0.570 ± 0.014 |
| FNDDS test foods | MLP (no graph) | yes | 0, 1, 2 | 0.608 ± 0.015 | 0.575 ± 0.010 | 0.639 ± 0.019 | 0.615 ± 0.020 | 0.884 ± 0.006 | 0.707 ± 0.015 | 0.592 ± 0.015 | 0.505 ± 0.017 |
| FNDDS test foods | Most frequent level | yes | – | 0.656 | 0.264 | 0.428 | 0.200 | 0.808 | 0.298 | 0.775 | 0.291 |
| Arab test dishes with a book recipe | M1 (R-GCN) | yes | 0 | 0.500 | 0.474 | 0.300 | 0.308 | 1.000 | – | 0.400 | 0.380 |
| Arab test dishes with a book recipe | USDA calculator | n/a | 0 | 0.700 | 0.686 | 0.550 | 0.563 | 1.000 | – | 0.450 | 0.321 |
| Arab test dishes with a book recipe | Most frequent level | yes | – | 0.800 | 0.444 | 0.300 | 0.231 | 1.000 | – | 0.900 | 0.474 |

- Mean ± SD over the seeds listed. Macro-F1 averages over the levels present in the set.
- Sugars on the Arab test dishes: every dish is low, so only accuracy exists (–).
- Most frequent level: the most common level of the training labels, for every dish.
- 30 Arab test dishes: labels per nutrient: fat 30, sat. fat 30, sugars 30, salt 30.
- 71 Arab training dishes (5-fold CV): labels per nutrient: fat 71, sat. fat 64, sugars 31, salt 65.
- FNDDS test foods: labels per nutrient: fat 360, sat. fat 360, sugars 360, salt 360.
- Arab test dishes with a book recipe: labels per nutrient: fat 20, sat. fat 20, sugars 9, salt 20.
