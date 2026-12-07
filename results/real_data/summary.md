# Real data: predictor ladder, per-candidate prophet, switch analysis

Average-case results on real batches (Meeting 4 batches, test period only). Ratios are per-batch E[value]/v*, averaged over batches with 95% CIs over batches. None of these are worst-case bounds.

## manifold

Predictor quality on test rows:

| predictor | MAE of log1p(value) | median abs rel error | share with error > 0.63 |
|---|---|---|---|
| weak | 0.484 | 0.351 | 0.248 |
| provided | 0.443 | 0.316 | 0.222 |

Test batches: 54, n per batch: 100. Meeting 4 pooled prophet threshold: 98.42.

| predictor | algorithm | mean ratio (95% CI) | P(best) | switch rate |
|---|---|---|---|---|
| weak | dynkin | 0.5854 [0.4546, 0.7162] | 0.352 | 0.000 |
| weak | blind_trust | 0.5294 [0.4626, 0.5961] | 0.000 | 0.000 |
| weak | fujii_yoshida | 0.6226 [0.4969, 0.7483] | 0.315 | 0.963 |
| weak | fujii_yoshida_refined | 0.5503 [0.4654, 0.6352] | 0.037 | 0.241 |
| weak | karisani_rosp | 0.5684 [0.4394, 0.6974] | 0.278 | 0.963 |
| weak | prophet_pooled_meeting4 | 0.4440 [0.3104, 0.5777] | 0.370 | 0.000 |
| weak | prophet_residual_global | 0.4439 [0.3103, 0.5775] | 0.352 | 0.000 |
| weak | prophet_residual_binned | 0.4809 [0.3466, 0.6153] | 0.389 | 0.000 |
| weak | prophet_additive_binned | 0.4809 [0.3466, 0.6153] | 0.389 | 0.000 |
| provided | dynkin | 0.5854 [0.4546, 0.7162] | 0.352 | 0.000 |
| provided | blind_trust | 0.7172 [0.6667, 0.7677] | 0.000 | 0.000 |
| provided | fujii_yoshida | 0.6442 [0.5201, 0.7683] | 0.315 | 0.963 |
| provided | fujii_yoshida_refined | 0.7307 [0.6679, 0.7935] | 0.037 | 0.111 |
| provided | karisani_rosp | 0.5902 [0.4620, 0.7183] | 0.303 | 0.963 |
| provided | prophet_pooled_meeting4 | 0.4440 [0.3104, 0.5777] | 0.370 | 0.000 |
| provided | prophet_residual_global | 0.0000 [0.0000, 0.0000] | 0.000 | 0.000 |
| provided | prophet_residual_binned | 0.0556 [-0.0061, 0.1172] | 0.056 | 0.000 |
| provided | prophet_additive_binned | 0.3519 [0.2233, 0.4804] | 0.352 | 0.000 |

Prophet calibration (share of test batches whose realized max is below the threshold; 0.5 if the per-candidate distributions are calibrated for the batch max):

| predictor | distribution model | share max < threshold | median threshold |
|---|---|---|---|
| weak | residual_global | 0.556 | 98.34 |
| weak | residual_binned | 0.519 | 98.32 |
| weak | additive_binned | 0.519 | 98.31 |
| provided | residual_global | 1.000 | 100.00 |
| provided | residual_binned | 0.944 | 100.00 |
| provided | additive_binned | 0.648 | 99.01 |

Distribution sources:
- manifold: residuals of pred_weak on training rows (value = pred x ratio, ratios pooled), 4400 rows; values truncated at the known cap 100
- manifold: residuals of pred_weak on training rows (value = pred x ratio, ratios per training decile of the prediction), 4400 rows; values truncated at the known cap 100
- manifold: residuals of pred_weak on training rows (value = pred + residual, residuals per training decile of the prediction), 4400 rows; values truncated at the known cap 100
- manifold: residuals of pred_provided on training rows (value = pred x ratio, ratios pooled), 4400 rows; values truncated at the known cap 100
- manifold: residuals of pred_provided on training rows (value = pred x ratio, ratios per training decile of the prediction), 4400 rows; values truncated at the known cap 100
- manifold: residuals of pred_provided on training rows (value = pred + residual, residuals per training decile of the prediction), 4400 rows; values truncated at the known cap 100

### Switch report: manifold, predictor weak

Switch report

| algorithm | runs | switch rate | top-10% trigger share | could-beat-ihat share |
|---|---|---|---|---|
| fujii_yoshida | 54 | 0.963 | 0.000 | 0.000 |
| fujii_yoshida_refined | 54 | 0.241 | 0.000 | 0.000 |
| karisani_rosp | 54 | 0.963 | 0.000 | 0.000 |

| algorithm | group | runs | mean ratio (95% CI) | mean ratio_without_switch (95% CI) | difference (95% CI) |
|---|---|---|---|---|---|
| fujii_yoshida | no switch | 2 | 0.5483 [0.3045, 0.7921] | 0.5483 [0.3045, 0.7921] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida | switch, trigger not top-10% | 52 | 0.6255 [0.4951, 0.7558] | 0.5287 [0.4596, 0.5977] | 0.0968 [-0.0400, 0.2336] |
| fujii_yoshida | switch, trigger could not beat ihat | 52 | 0.6255 [0.4951, 0.7558] | 0.5287 [0.4596, 0.5977] | 0.0968 [-0.0400, 0.2336] |
| fujii_yoshida_refined | no switch | 41 | 0.6276 [0.5663, 0.6889] | 0.6276 [0.5663, 0.6889] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida_refined | switch, trigger not top-10% | 13 | 0.3066 [0.0464, 0.5668] | 0.2197 [0.1773, 0.2621] | 0.0869 [-0.1975, 0.3713] |
| fujii_yoshida_refined | switch, trigger could not beat ihat | 13 | 0.3066 [0.0464, 0.5668] | 0.2197 [0.1773, 0.2621] | 0.0869 [-0.1975, 0.3713] |
| karisani_rosp | no switch | 2 | 0.5483 [0.3045, 0.7921] | 0.5483 [0.3045, 0.7921] | 0.0000 [0.0000, 0.0000] |
| karisani_rosp | switch, trigger not top-10% | 52 | 0.5692 [0.4353, 0.7030] | 0.5287 [0.4596, 0.5977] | 0.0405 [-0.1036, 0.1846] |
| karisani_rosp | switch, trigger could not beat ihat | 52 | 0.5692 [0.4353, 0.7030] | 0.5287 [0.4596, 0.5977] | 0.0405 [-0.1036, 0.1846] |

ratio = E[value]/v* for the run; ratio_without_switch = v(ihat)/v*, the outcome had the algorithm stayed in prediction mode. Difference = ratio - ratio_without_switch. CIs are over runs (runs on the same instance are not independent across instances; treat as descriptive).

Near-zero-value hypothesis (Karisani ROSP switches only):

- switches: 52
- median trigger value percentile in batch: 0.150
- share of triggers in bottom 10% of batch: 0.327
- share of triggers in bottom 1% of batch: 0.019
- share of triggers over-predicted (pred > value): 1.000
- median trigger value: 22.420
- median trigger error: 1.242

### Switch report: manifold, predictor provided

Switch report

| algorithm | runs | switch rate | top-10% trigger share | could-beat-ihat share |
|---|---|---|---|---|
| fujii_yoshida | 54 | 0.963 | 0.000 | 0.000 |
| fujii_yoshida_refined | 54 | 0.111 | 0.000 | 0.000 |
| karisani_rosp | 54 | 0.963 | 0.000 | 0.000 |

| algorithm | group | runs | mean ratio (95% CI) | mean ratio_without_switch (95% CI) | difference (95% CI) |
|---|---|---|---|---|---|
| fujii_yoshida | no switch | 2 | 0.6358 [0.4599, 0.8117] | 0.6358 [0.4599, 0.8117] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida | switch, trigger not top-10% | 52 | 0.6445 [0.5157, 0.7734] | 0.7204 [0.6683, 0.7724] | -0.0758 [-0.2083, 0.0567] |
| fujii_yoshida | switch, trigger could not beat ihat | 52 | 0.6445 [0.5157, 0.7734] | 0.7204 [0.6683, 0.7724] | -0.0758 [-0.2083, 0.0567] |
| fujii_yoshida_refined | no switch | 48 | 0.7600 [0.7169, 0.8030] | 0.7600 [0.7169, 0.8030] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida_refined | switch, trigger not top-10% | 6 | 0.4966 [0.0613, 0.9319] | 0.3752 [0.3220, 0.4283] | 0.1214 [-0.3397, 0.5825] |
| fujii_yoshida_refined | switch, trigger could not beat ihat | 6 | 0.4966 [0.0613, 0.9319] | 0.3752 [0.3220, 0.4283] | 0.1214 [-0.3397, 0.5825] |
| karisani_rosp | no switch | 2 | 0.6358 [0.4599, 0.8117] | 0.6358 [0.4599, 0.8117] | 0.0000 [0.0000, 0.0000] |
| karisani_rosp | switch, trigger not top-10% | 52 | 0.5884 [0.4554, 0.7214] | 0.7204 [0.6683, 0.7724] | -0.1319 [-0.2712, 0.0073] |
| karisani_rosp | switch, trigger could not beat ihat | 52 | 0.5884 [0.4554, 0.7214] | 0.7204 [0.6683, 0.7724] | -0.1319 [-0.2712, 0.0073] |

ratio = E[value]/v* for the run; ratio_without_switch = v(ihat)/v*, the outcome had the algorithm stayed in prediction mode. Difference = ratio - ratio_without_switch. CIs are over runs (runs on the same instance are not independent across instances; treat as descriptive).

Near-zero-value hypothesis (Karisani ROSP switches only):

- switches: 52
- median trigger value percentile in batch: 0.130
- share of triggers in bottom 10% of batch: 0.404
- share of triggers in bottom 1% of batch: 0.000
- share of triggers over-predicted (pred > value): 1.000
- median trigger value: 20.650
- median trigger error: 1.254

## llm

Predictor quality on test rows:

| predictor | MAE of log1p(value) | median abs rel error | share with error > 0.63 |
|---|---|---|---|
| weak | 1.150 | 0.857 | 0.650 |
| lgbm | 1.034 | 0.684 | 0.544 |
| lgbm_lag | 1.037 | 0.682 | 0.540 |

Test batches: 120, n per batch: 500. Meeting 4 pooled prophet threshold: 1024.00.

| predictor | algorithm | mean ratio (95% CI) | P(best) | switch rate |
|---|---|---|---|---|
| weak | dynkin | 0.6248 [0.5462, 0.7034] | 0.358 | 0.000 |
| weak | blind_trust | 0.1191 [0.0879, 0.1503] | 0.008 | 0.000 |
| weak | fujii_yoshida | 0.7029 [0.6318, 0.7739] | 0.400 | 1.000 |
| weak | fujii_yoshida_refined | 0.7029 [0.6318, 0.7739] | 0.400 | 1.000 |
| weak | karisani_rosp | 0.6829 [0.6094, 0.7563] | 0.383 | 1.000 |
| weak | prophet_pooled_meeting4 | 0.3985 [0.3108, 0.4862] | 0.350 | 0.000 |
| weak | prophet_residual_global | 0.3636 [0.2777, 0.4496] | 0.325 | 0.000 |
| weak | prophet_residual_binned | 0.3208 [0.2377, 0.4040] | 0.275 | 0.000 |
| weak | prophet_additive_binned | 0.3387 [0.2542, 0.4233] | 0.292 | 0.000 |
| lgbm | dynkin | 0.6248 [0.5462, 0.7034] | 0.358 | 0.000 |
| lgbm | blind_trust | 0.1974 [0.1623, 0.2326] | 0.000 | 0.000 |
| lgbm | fujii_yoshida | 0.7029 [0.6318, 0.7739] | 0.400 | 1.000 |
| lgbm | fujii_yoshida_refined | 0.6984 [0.6273, 0.7694] | 0.400 | 0.983 |
| lgbm | karisani_rosp | 0.6829 [0.6094, 0.7563] | 0.383 | 1.000 |
| lgbm | prophet_pooled_meeting4 | 0.3985 [0.3108, 0.4862] | 0.350 | 0.000 |
| lgbm | prophet_residual_global | 0.0000 [0.0000, 0.0000] | 0.000 | 0.000 |
| lgbm | prophet_residual_binned | 0.2083 [0.1354, 0.2813] | 0.192 | 0.000 |
| lgbm | prophet_additive_binned | 0.2560 [0.1780, 0.3340] | 0.225 | 0.000 |
| lgbm_lag | dynkin | 0.6248 [0.5462, 0.7034] | 0.358 | 0.000 |
| lgbm_lag | blind_trust | 0.2149 [0.1791, 0.2508] | 0.000 | 0.000 |
| lgbm_lag | fujii_yoshida | 0.7029 [0.6318, 0.7739] | 0.400 | 1.000 |
| lgbm_lag | fujii_yoshida_refined | 0.6956 [0.6248, 0.7663] | 0.392 | 0.958 |
| lgbm_lag | karisani_rosp | 0.6829 [0.6094, 0.7563] | 0.383 | 1.000 |
| lgbm_lag | prophet_pooled_meeting4 | 0.3985 [0.3108, 0.4862] | 0.350 | 0.000 |
| lgbm_lag | prophet_residual_global | 0.0000 [0.0000, 0.0000] | 0.000 | 0.000 |
| lgbm_lag | prophet_residual_binned | 0.1583 [0.0927, 0.2239] | 0.150 | 0.000 |
| lgbm_lag | prophet_additive_binned | 0.2583 [0.1797, 0.3370] | 0.242 | 0.000 |

Prophet calibration (share of test batches whose realized max is below the threshold; 0.5 if the per-candidate distributions are calibrated for the batch max):

| predictor | distribution model | share max < threshold | median threshold |
|---|---|---|---|
| weak | residual_global | 0.633 | 1024.00 |
| weak | residual_binned | 0.675 | 1024.00 |
| weak | additive_binned | 0.658 | 1024.00 |
| lgbm | residual_global | 1.000 | 1875.20 |
| lgbm | residual_binned | 0.792 | 1087.80 |
| lgbm | additive_binned | 0.742 | 1027.00 |
| lgbm_lag | residual_global | 1.000 | 1750.10 |
| lgbm_lag | residual_binned | 0.842 | 1152.71 |
| lgbm_lag | additive_binned | 0.742 | 1029.90 |

Distribution sources:
- llm: residuals of pred_weak on training rows (value = pred x ratio, ratios pooled), 24000 rows
- llm: residuals of pred_weak on training rows (value = pred x ratio, ratios per training decile of the prediction), 24000 rows
- llm: residuals of pred_weak on training rows (value = pred + residual, residuals per training decile of the prediction), 24000 rows
- llm: residuals of pred_lgbm on training rows (value = pred x ratio, ratios pooled), 24000 rows
- llm: residuals of pred_lgbm on training rows (value = pred x ratio, ratios per training decile of the prediction), 24000 rows
- llm: residuals of pred_lgbm on training rows (value = pred + residual, residuals per training decile of the prediction), 24000 rows
- llm: residuals of pred_lgbm_lag on training rows (value = pred x ratio, ratios pooled), 24000 rows
- llm: residuals of pred_lgbm_lag on training rows (value = pred x ratio, ratios per training decile of the prediction), 24000 rows
- llm: residuals of pred_lgbm_lag on training rows (value = pred + residual, residuals per training decile of the prediction), 24000 rows

### Switch report: llm, predictor weak

Switch report

| algorithm | runs | switch rate | top-10% trigger share | could-beat-ihat share |
|---|---|---|---|---|
| fujii_yoshida | 120 | 1.000 | 0.142 | 0.358 |
| fujii_yoshida_refined | 120 | 1.000 | 0.425 | 1.000 |
| karisani_rosp | 120 | 1.000 | 0.133 | 0.358 |

| algorithm | group | runs | mean ratio (95% CI) | mean ratio_without_switch (95% CI) | difference (95% CI) |
|---|---|---|---|---|---|
| fujii_yoshida | switch, trigger top-10% | 17 | 0.6167 [0.4132, 0.8203] | 0.1250 [0.0502, 0.1997] | 0.4918 [0.2980, 0.6856] |
| fujii_yoshida | switch, trigger not top-10% | 103 | 0.7171 [0.6414, 0.7928] | 0.1181 [0.0839, 0.1524] | 0.5989 [0.5206, 0.6772] |
| fujii_yoshida | switch, trigger could beat ihat | 43 | 0.6826 [0.5638, 0.8014] | 0.0922 [0.0580, 0.1265] | 0.5904 [0.4733, 0.7075] |
| fujii_yoshida | switch, trigger could not beat ihat | 77 | 0.7141 [0.6251, 0.8032] | 0.1341 [0.0897, 0.1786] | 0.5800 [0.4871, 0.6729] |
| fujii_yoshida_refined | switch, trigger top-10% | 51 | 0.7032 [0.5955, 0.8108] | 0.1271 [0.0775, 0.1768] | 0.5761 [0.4704, 0.6817] |
| fujii_yoshida_refined | switch, trigger not top-10% | 69 | 0.7026 [0.6074, 0.7978] | 0.1132 [0.0730, 0.1534] | 0.5894 [0.4895, 0.6893] |
| fujii_yoshida_refined | switch, trigger could beat ihat | 120 | 0.7029 [0.6318, 0.7739] | 0.1191 [0.0879, 0.1503] | 0.5837 [0.5111, 0.6564] |
| karisani_rosp | switch, trigger top-10% | 16 | 0.5928 [0.3820, 0.8036] | 0.1121 [0.0371, 0.1870] | 0.4807 [0.2757, 0.6857] |
| karisani_rosp | switch, trigger not top-10% | 104 | 0.6967 [0.6184, 0.7751] | 0.1202 [0.0860, 0.1544] | 0.5765 [0.4965, 0.6566] |
| karisani_rosp | switch, trigger could beat ihat | 43 | 0.6418 [0.5165, 0.7672] | 0.0922 [0.0580, 0.1265] | 0.5496 [0.4269, 0.6724] |
| karisani_rosp | switch, trigger could not beat ihat | 77 | 0.7058 [0.6150, 0.7966] | 0.1341 [0.0897, 0.1786] | 0.5717 [0.4774, 0.6660] |

ratio = E[value]/v* for the run; ratio_without_switch = v(ihat)/v*, the outcome had the algorithm stayed in prediction mode. Difference = ratio - ratio_without_switch. CIs are over runs (runs on the same instance are not independent across instances; treat as descriptive).

Near-zero-value hypothesis (Karisani ROSP switches only):

- switches: 120
- median trigger value percentile in batch: 0.311
- share of triggers in bottom 10% of batch: 0.158
- share of triggers in bottom 1% of batch: 0.008
- share of triggers over-predicted (pred > value): 0.642
- median trigger value: 19.500
- median trigger error: 1.051

### Switch report: llm, predictor lgbm

Switch report

| algorithm | runs | switch rate | top-10% trigger share | could-beat-ihat share |
|---|---|---|---|---|
| fujii_yoshida | 120 | 1.000 | 0.167 | 0.342 |
| fujii_yoshida_refined | 120 | 0.983 | 1.000 | 1.000 |
| karisani_rosp | 120 | 1.000 | 0.167 | 0.350 |

| algorithm | group | runs | mean ratio (95% CI) | mean ratio_without_switch (95% CI) | difference (95% CI) |
|---|---|---|---|---|---|
| fujii_yoshida | switch, trigger top-10% | 20 | 0.6338 [0.4407, 0.8269] | 0.2204 [0.1328, 0.3080] | 0.4134 [0.1963, 0.6304] |
| fujii_yoshida | switch, trigger not top-10% | 100 | 0.7167 [0.6405, 0.7928] | 0.1928 [0.1544, 0.2313] | 0.5238 [0.4421, 0.6056] |
| fujii_yoshida | switch, trigger could beat ihat | 41 | 0.6338 [0.5030, 0.7647] | 0.2328 [0.1699, 0.2958] | 0.4010 [0.2581, 0.5440] |
| fujii_yoshida | switch, trigger could not beat ihat | 79 | 0.7387 [0.6553, 0.8220] | 0.1790 [0.1371, 0.2210] | 0.5596 [0.4707, 0.6486] |
| fujii_yoshida_refined | no switch | 2 | 0.1825 [0.1678, 0.1972] | 0.1825 [0.1678, 0.1972] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida_refined | switch, trigger top-10% | 118 | 0.7071 [0.6359, 0.7783] | 0.1977 [0.1620, 0.2334] | 0.5094 [0.4319, 0.5869] |
| fujii_yoshida_refined | switch, trigger could beat ihat | 118 | 0.7071 [0.6359, 0.7783] | 0.1977 [0.1620, 0.2334] | 0.5094 [0.4319, 0.5869] |
| karisani_rosp | switch, trigger top-10% | 20 | 0.6338 [0.4407, 0.8269] | 0.2204 [0.1328, 0.3080] | 0.4134 [0.1963, 0.6304] |
| karisani_rosp | switch, trigger not top-10% | 100 | 0.6927 [0.6132, 0.7722] | 0.1928 [0.1544, 0.2313] | 0.4999 [0.4137, 0.5860] |
| karisani_rosp | switch, trigger could beat ihat | 42 | 0.6008 [0.4668, 0.7348] | 0.2296 [0.1678, 0.2913] | 0.3712 [0.2205, 0.5219] |
| karisani_rosp | switch, trigger could not beat ihat | 78 | 0.7271 [0.6411, 0.8131] | 0.1801 [0.1377, 0.2225] | 0.5470 [0.4562, 0.6378] |

ratio = E[value]/v* for the run; ratio_without_switch = v(ihat)/v*, the outcome had the algorithm stayed in prediction mode. Difference = ratio - ratio_without_switch. CIs are over runs (runs on the same instance are not independent across instances; treat as descriptive).

Near-zero-value hypothesis (Karisani ROSP switches only):

- switches: 120
- median trigger value percentile in batch: 0.284
- share of triggers in bottom 10% of batch: 0.208
- share of triggers in bottom 1% of batch: 0.008
- share of triggers over-predicted (pred > value): 0.625
- median trigger value: 16.500
- median trigger error: 1.442

### Switch report: llm, predictor lgbm_lag

Switch report

| algorithm | runs | switch rate | top-10% trigger share | could-beat-ihat share |
|---|---|---|---|---|
| fujii_yoshida | 120 | 1.000 | 0.167 | 0.317 |
| fujii_yoshida_refined | 120 | 0.958 | 0.922 | 0.922 |
| karisani_rosp | 120 | 1.000 | 0.158 | 0.317 |

| algorithm | group | runs | mean ratio (95% CI) | mean ratio_without_switch (95% CI) | difference (95% CI) |
|---|---|---|---|---|---|
| fujii_yoshida | switch, trigger top-10% | 20 | 0.5838 [0.3850, 0.7825] | 0.2820 [0.1957, 0.3683] | 0.3018 [0.0780, 0.5255] |
| fujii_yoshida | switch, trigger not top-10% | 100 | 0.7267 [0.6516, 0.8017] | 0.2015 [0.1624, 0.2406] | 0.5252 [0.4403, 0.6100] |
| fujii_yoshida | switch, trigger could beat ihat | 38 | 0.5966 [0.4539, 0.7394] | 0.2450 [0.1875, 0.3025] | 0.3516 [0.1923, 0.5109] |
| fujii_yoshida | switch, trigger could not beat ihat | 82 | 0.7521 [0.6735, 0.8306] | 0.2010 [0.1558, 0.2461] | 0.5511 [0.4610, 0.6412] |
| fujii_yoshida_refined | no switch | 5 | 0.4131 [0.3424, 0.4838] | 0.4131 [0.3424, 0.4838] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida_refined | switch, trigger top-10% | 106 | 0.6926 [0.6142, 0.7709] | 0.2213 [0.1830, 0.2595] | 0.4713 [0.3833, 0.5594] |
| fujii_yoshida_refined | switch, trigger not top-10% | 9 | 0.8875 [0.8298, 0.9452] | 0.0303 [0.0172, 0.0434] | 0.8572 [0.8061, 0.9082] |
| fujii_yoshida_refined | switch, trigger could beat ihat | 106 | 0.6926 [0.6142, 0.7709] | 0.2213 [0.1830, 0.2595] | 0.4713 [0.3833, 0.5594] |
| fujii_yoshida_refined | switch, trigger could not beat ihat | 9 | 0.8875 [0.8298, 0.9452] | 0.0303 [0.0172, 0.0434] | 0.8572 [0.8061, 0.9082] |
| karisani_rosp | switch, trigger top-10% | 19 | 0.6552 [0.4667, 0.8437] | 0.2760 [0.1835, 0.3686] | 0.3792 [0.1582, 0.6002] |
| karisani_rosp | switch, trigger not top-10% | 101 | 0.6881 [0.6080, 0.7682] | 0.2034 [0.1647, 0.2421] | 0.4847 [0.3947, 0.5747] |
| karisani_rosp | switch, trigger could beat ihat | 38 | 0.6105 [0.4723, 0.7487] | 0.2513 [0.1894, 0.3132] | 0.3592 [0.2044, 0.5141] |
| karisani_rosp | switch, trigger could not beat ihat | 82 | 0.7164 [0.6305, 0.8024] | 0.1981 [0.1544, 0.2418] | 0.5183 [0.4210, 0.6157] |

ratio = E[value]/v* for the run; ratio_without_switch = v(ihat)/v*, the outcome had the algorithm stayed in prediction mode. Difference = ratio - ratio_without_switch. CIs are over runs (runs on the same instance are not independent across instances; treat as descriptive).

Near-zero-value hypothesis (Karisani ROSP switches only):

- switches: 120
- median trigger value percentile in batch: 0.311
- share of triggers in bottom 10% of batch: 0.200
- share of triggers in bottom 1% of batch: 0.008
- share of triggers over-predicted (pred > value): 0.600
- median trigger value: 20.000
- median trigger error: 1.603

## Semi-synthetic predictor ladder (real values, prediction = value * exp(sigma Z))

| dataset | sigma | algorithm | mean ratio (95% CI) | switch rate | median eps |
|---|---|---|---|---|---|
| manifold | 0.02 | blind_trust | 0.9900 [0.9865, 0.9935] | 0.000 | 0.055 |
| manifold | 0.02 | fujii_yoshida | 0.9900 [0.9865, 0.9935] | 0.000 | 0.055 |
| manifold | 0.02 | fujii_yoshida_refined | 0.9900 [0.9865, 0.9935] | 0.000 | 0.055 |
| manifold | 0.02 | karisani_rosp | 0.9900 [0.9865, 0.9935] | 0.000 | 0.055 |
| manifold | 0.02 | dynkin | 0.5854 [0.4546, 0.7162] | 0.000 | 0.055 |
| manifold | 0.05 | blind_trust | 0.9724 [0.9629, 0.9819] | 0.000 | 0.135 |
| manifold | 0.05 | fujii_yoshida | 0.9724 [0.9629, 0.9819] | 0.000 | 0.135 |
| manifold | 0.05 | fujii_yoshida_refined | 0.9724 [0.9629, 0.9819] | 0.000 | 0.135 |
| manifold | 0.05 | karisani_rosp | 0.9724 [0.9629, 0.9819] | 0.000 | 0.135 |
| manifold | 0.05 | dynkin | 0.5854 [0.4546, 0.7162] | 0.000 | 0.135 |
| manifold | 0.1 | blind_trust | 0.9632 [0.9515, 0.9748] | 0.000 | 0.278 |
| manifold | 0.1 | fujii_yoshida | 0.9632 [0.9515, 0.9748] | 0.000 | 0.278 |
| manifold | 0.1 | fujii_yoshida_refined | 0.9632 [0.9515, 0.9748] | 0.000 | 0.278 |
| manifold | 0.1 | karisani_rosp | 0.9632 [0.9515, 0.9748] | 0.000 | 0.278 |
| manifold | 0.1 | dynkin | 0.5854 [0.4546, 0.7162] | 0.000 | 0.278 |
| manifold | 0.2 | blind_trust | 0.9215 [0.9016, 0.9414] | 0.000 | 0.611 |
| manifold | 0.2 | fujii_yoshida | 0.7958 [0.7052, 0.8864] | 0.333 | 0.611 |
| manifold | 0.2 | fujii_yoshida_refined | 0.8642 [0.7964, 0.9319] | 0.130 | 0.611 |
| manifold | 0.2 | karisani_rosp | 0.7674 [0.6728, 0.8619] | 0.352 | 0.611 |
| manifold | 0.2 | dynkin | 0.5854 [0.4546, 0.7162] | 0.000 | 0.611 |
| manifold | 0.4 | blind_trust | 0.9049 [0.8820, 0.9277] | 0.000 | 1.544 |
| manifold | 0.4 | fujii_yoshida | 0.6392 [0.5123, 0.7661] | 1.000 | 1.544 |
| manifold | 0.4 | fujii_yoshida_refined | 0.5108 [0.3780, 0.6436] | 0.907 | 1.544 |
| manifold | 0.4 | karisani_rosp | 0.5662 [0.4382, 0.6942] | 1.000 | 1.544 |
| manifold | 0.4 | dynkin | 0.5854 [0.4546, 0.7162] | 0.000 | 1.544 |
| manifold | 0.8 | blind_trust | 0.7693 [0.7225, 0.8160] | 0.000 | 6.220 |
| manifold | 0.8 | fujii_yoshida | 0.6392 [0.5123, 0.7661] | 1.000 | 6.220 |
| manifold | 0.8 | fujii_yoshida_refined | 0.4407 [0.3080, 0.5734] | 1.000 | 6.220 |
| manifold | 0.8 | karisani_rosp | 0.5788 [0.4490, 0.7087] | 1.000 | 6.220 |
| manifold | 0.8 | dynkin | 0.5854 [0.4546, 0.7162] | 0.000 | 6.220 |
| llm | 0.02 | blind_trust | 0.9991 [0.9985, 0.9997] | 0.000 | 0.064 |
| llm | 0.02 | fujii_yoshida | 0.9991 [0.9985, 0.9997] | 0.000 | 0.064 |
| llm | 0.02 | fujii_yoshida_refined | 0.9991 [0.9985, 0.9997] | 0.000 | 0.064 |
| llm | 0.02 | karisani_rosp | 0.9991 [0.9985, 0.9997] | 0.000 | 0.064 |
| llm | 0.02 | dynkin | 0.6248 [0.5462, 0.7034] | 0.000 | 0.064 |
| llm | 0.05 | blind_trust | 0.9961 [0.9934, 0.9987] | 0.000 | 0.162 |
| llm | 0.05 | fujii_yoshida | 0.9961 [0.9934, 0.9987] | 0.000 | 0.162 |
| llm | 0.05 | fujii_yoshida_refined | 0.9961 [0.9934, 0.9987] | 0.000 | 0.162 |
| llm | 0.05 | karisani_rosp | 0.9961 [0.9934, 0.9987] | 0.000 | 0.162 |
| llm | 0.05 | dynkin | 0.6248 [0.5462, 0.7034] | 0.000 | 0.162 |
| llm | 0.1 | blind_trust | 0.9811 [0.9726, 0.9896] | 0.000 | 0.352 |
| llm | 0.1 | fujii_yoshida | 0.9811 [0.9726, 0.9896] | 0.000 | 0.352 |
| llm | 0.1 | fujii_yoshida_refined | 0.9811 [0.9726, 0.9896] | 0.000 | 0.352 |
| llm | 0.1 | karisani_rosp | 0.9811 [0.9726, 0.9896] | 0.000 | 0.352 |
| llm | 0.1 | dynkin | 0.6248 [0.5462, 0.7034] | 0.000 | 0.352 |
| llm | 0.2 | blind_trust | 0.9106 [0.8885, 0.9328] | 0.000 | 0.829 |
| llm | 0.2 | fujii_yoshida | 0.7708 [0.7104, 0.8312] | 0.708 | 0.829 |
| llm | 0.2 | fujii_yoshida_refined | 0.9093 [0.8806, 0.9381] | 0.050 | 0.829 |
| llm | 0.2 | karisani_rosp | 0.7154 [0.6562, 0.7746] | 0.750 | 0.829 |
| llm | 0.2 | dynkin | 0.6248 [0.5462, 0.7034] | 0.000 | 0.829 |
| llm | 0.4 | blind_trust | 0.8069 [0.7730, 0.8407] | 0.000 | 2.298 |
| llm | 0.4 | fujii_yoshida | 0.7029 [0.6318, 0.7739] | 1.000 | 2.298 |
| llm | 0.4 | fujii_yoshida_refined | 0.6681 [0.5898, 0.7463] | 0.667 | 2.298 |
| llm | 0.4 | karisani_rosp | 0.6520 [0.5808, 0.7232] | 1.000 | 2.298 |
| llm | 0.4 | dynkin | 0.6248 [0.5462, 0.7034] | 0.000 | 2.298 |
| llm | 0.8 | blind_trust | 0.6385 [0.5962, 0.6807] | 0.000 | 10.323 |
| llm | 0.8 | fujii_yoshida | 0.7029 [0.6318, 0.7739] | 1.000 | 10.323 |
| llm | 0.8 | fujii_yoshida_refined | 0.5109 [0.4253, 0.5966] | 1.000 | 10.323 |
| llm | 0.8 | karisani_rosp | 0.6668 [0.5945, 0.7391] | 1.000 | 10.323 |
| llm | 0.8 | dynkin | 0.6248 [0.5462, 0.7034] | 0.000 | 10.323 |
