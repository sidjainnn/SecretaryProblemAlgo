# Stochastic benchmark on real-data prediction models, E[ALG]/E[max]

Not a worst-case competitive ratio. Values are redrawn independently from per-candidate
distributions fitted on training residuals; predictions are the real test-batch predictions;
arrival times are uniform. 12 test batches per dataset (fixed seed 777), {'manifold': 300, 'llm': 80} draws per batch, E[max] from 20000 draws. CIs are over batches.

| dataset | predictor | distribution model | algorithm | E[ALG]/E[max] (95% CI) | switch rate |
|---|---|---|---|---|---|
| manifold | weak | residual_global | prophet_median_max | 0.5024 [0.4851, 0.5197] | 0.000 |
| manifold | weak | residual_global | dynkin | 0.6103 [0.5900, 0.6306] | 0.000 |
| manifold | weak | residual_global | blind_trust | 0.5146 [0.5057, 0.5235] | 0.000 |
| manifold | weak | residual_global | fujii_yoshida | 0.6622 [0.6466, 0.6778] | 0.968 |
| manifold | weak | residual_global | fujii_yoshida_refined | 0.5759 [0.5665, 0.5852] | 0.236 |
| manifold | weak | residual_global | karisani_rosp | 0.6453 [0.6292, 0.6613] | 0.969 |
| manifold | weak | residual_binned | prophet_median_max | 0.5180 [0.5021, 0.5340] | 0.000 |
| manifold | weak | residual_binned | dynkin | 0.6143 [0.5941, 0.6344] | 0.000 |
| manifold | weak | residual_binned | blind_trust | 0.5228 [0.5171, 0.5285] | 0.000 |
| manifold | weak | residual_binned | fujii_yoshida | 0.6675 [0.6476, 0.6873] | 0.966 |
| manifold | weak | residual_binned | fujii_yoshida_refined | 0.5824 [0.5707, 0.5940] | 0.219 |
| manifold | weak | residual_binned | karisani_rosp | 0.6500 [0.6311, 0.6689] | 0.966 |
| manifold | weak | additive_binned | prophet_median_max | 0.5126 [0.4903, 0.5349] | 0.000 |
| manifold | weak | additive_binned | dynkin | 0.6254 [0.6094, 0.6414] | 0.000 |
| manifold | weak | additive_binned | blind_trust | 0.5102 [0.5013, 0.5191] | 0.000 |
| manifold | weak | additive_binned | fujii_yoshida | 0.6720 [0.6570, 0.6871] | 0.967 |
| manifold | weak | additive_binned | fujii_yoshida_refined | 0.5707 [0.5620, 0.5794] | 0.228 |
| manifold | weak | additive_binned | karisani_rosp | 0.6550 [0.6402, 0.6698] | 0.967 |
| manifold | provided | residual_global | prophet_median_max | 0.9942 [0.9911, 0.9972] | 0.000 |
| manifold | provided | residual_global | dynkin | 0.6259 [0.6074, 0.6443] | 0.000 |
| manifold | provided | residual_global | blind_trust | 0.7047 [0.6891, 0.7203] | 0.000 |
| manifold | provided | residual_global | fujii_yoshida | 0.6835 [0.6655, 0.7016] | 0.961 |
| manifold | provided | residual_global | fujii_yoshida_refined | 0.7365 [0.7210, 0.7520] | 0.199 |
| manifold | provided | residual_global | karisani_rosp | 0.6597 [0.6416, 0.6778] | 0.963 |
| manifold | provided | residual_binned | prophet_median_max | 0.5427 [0.5024, 0.5831] | 0.000 |
| manifold | provided | residual_binned | dynkin | 0.6280 [0.6150, 0.6411] | 0.000 |
| manifold | provided | residual_binned | blind_trust | 0.7380 [0.7198, 0.7563] | 0.000 |
| manifold | provided | residual_binned | fujii_yoshida | 0.6947 [0.6814, 0.7081] | 0.961 |
| manifold | provided | residual_binned | fujii_yoshida_refined | 0.7517 [0.7340, 0.7694] | 0.126 |
| manifold | provided | residual_binned | karisani_rosp | 0.6661 [0.6524, 0.6797] | 0.962 |
| manifold | provided | additive_binned | prophet_median_max | 0.5191 [0.5016, 0.5365] | 0.000 |
| manifold | provided | additive_binned | dynkin | 0.6331 [0.6145, 0.6516] | 0.000 |
| manifold | provided | additive_binned | blind_trust | 0.7481 [0.7295, 0.7667] | 0.000 |
| manifold | provided | additive_binned | fujii_yoshida | 0.6954 [0.6804, 0.7104] | 0.957 |
| manifold | provided | additive_binned | fujii_yoshida_refined | 0.7548 [0.7368, 0.7727] | 0.094 |
| manifold | provided | additive_binned | karisani_rosp | 0.6671 [0.6517, 0.6826] | 0.958 |
| llm | weak | residual_global | prophet_median_max | 0.5538 [0.5229, 0.5847] | 0.000 |
| llm | weak | residual_global | dynkin | 0.5795 [0.5485, 0.6106] | 0.000 |
| llm | weak | residual_global | blind_trust | 0.1047 [0.0960, 0.1135] | 0.000 |
| llm | weak | residual_global | fujii_yoshida | 0.6144 [0.5822, 0.6466] | 0.999 |
| llm | weak | residual_global | fujii_yoshida_refined | 0.6136 [0.5816, 0.6456] | 0.998 |
| llm | weak | residual_global | karisani_rosp | 0.6117 [0.5789, 0.6445] | 0.999 |
| llm | weak | residual_binned | prophet_median_max | 0.5383 [0.5037, 0.5729] | 0.000 |
| llm | weak | residual_binned | dynkin | 0.6062 [0.5836, 0.6289] | 0.000 |
| llm | weak | residual_binned | blind_trust | 0.1130 [0.0953, 0.1306] | 0.000 |
| llm | weak | residual_binned | fujii_yoshida | 0.6440 [0.6242, 0.6638] | 0.999 |
| llm | weak | residual_binned | fujii_yoshida_refined | 0.6431 [0.6226, 0.6636] | 0.997 |
| llm | weak | residual_binned | karisani_rosp | 0.6306 [0.6094, 0.6518] | 0.999 |
| llm | weak | additive_binned | prophet_median_max | 0.6283 [0.5866, 0.6699] | 0.000 |
| llm | weak | additive_binned | dynkin | 0.5904 [0.5736, 0.6072] | 0.000 |
| llm | weak | additive_binned | blind_trust | 0.0971 [0.0881, 0.1060] | 0.000 |
| llm | weak | additive_binned | fujii_yoshida | 0.6322 [0.6084, 0.6561] | 1.000 |
| llm | weak | additive_binned | fujii_yoshida_refined | 0.6323 [0.6084, 0.6562] | 0.999 |
| llm | weak | additive_binned | karisani_rosp | 0.6181 [0.5956, 0.6406] | 1.000 |
| llm | lgbm | residual_global | prophet_median_max | 0.6198 [0.5728, 0.6667] | 0.000 |
| llm | lgbm | residual_global | dynkin | 0.5610 [0.5202, 0.6019] | 0.000 |
| llm | lgbm | residual_global | blind_trust | 0.1690 [0.1500, 0.1880] | 0.000 |
| llm | lgbm | residual_global | fujii_yoshida | 0.5847 [0.5433, 0.6261] | 0.998 |
| llm | lgbm | residual_global | fujii_yoshida_refined | 0.5779 [0.5343, 0.6215] | 0.982 |
| llm | lgbm | residual_global | karisani_rosp | 0.5671 [0.5262, 0.6080] | 0.998 |
| llm | lgbm | residual_binned | prophet_median_max | 0.5572 [0.5177, 0.5968] | 0.000 |
| llm | lgbm | residual_binned | dynkin | 0.6050 [0.5730, 0.6369] | 0.000 |
| llm | lgbm | residual_binned | blind_trust | 0.2920 [0.2733, 0.3107] | 0.000 |
| llm | lgbm | residual_binned | fujii_yoshida | 0.6450 [0.6167, 0.6734] | 0.999 |
| llm | lgbm | residual_binned | fujii_yoshida_refined | 0.6435 [0.6152, 0.6717] | 0.995 |
| llm | lgbm | residual_binned | karisani_rosp | 0.6384 [0.6122, 0.6646] | 0.999 |
| llm | lgbm | additive_binned | prophet_median_max | 0.5349 [0.5058, 0.5640] | 0.000 |
| llm | lgbm | additive_binned | dynkin | 0.6059 [0.5796, 0.6323] | 0.000 |
| llm | lgbm | additive_binned | blind_trust | 0.2755 [0.2622, 0.2889] | 0.000 |
| llm | lgbm | additive_binned | fujii_yoshida | 0.6431 [0.6207, 0.6655] | 0.999 |
| llm | lgbm | additive_binned | fujii_yoshida_refined | 0.6378 [0.6148, 0.6609] | 0.986 |
| llm | lgbm | additive_binned | karisani_rosp | 0.6307 [0.6047, 0.6567] | 0.999 |
| llm | lgbm_lag | residual_global | prophet_median_max | 0.5810 [0.5326, 0.6294] | 0.000 |
| llm | lgbm_lag | residual_global | dynkin | 0.5073 [0.4778, 0.5367] | 0.000 |
| llm | lgbm_lag | residual_global | blind_trust | 0.2111 [0.1841, 0.2381] | 0.000 |
| llm | lgbm_lag | residual_global | fujii_yoshida | 0.5448 [0.5203, 0.5693] | 0.996 |
| llm | lgbm_lag | residual_global | fujii_yoshida_refined | 0.5307 [0.5057, 0.5556] | 0.949 |
| llm | lgbm_lag | residual_global | karisani_rosp | 0.5245 [0.4979, 0.5510] | 0.997 |
| llm | lgbm_lag | residual_binned | prophet_median_max | 0.5980 [0.5592, 0.6368] | 0.000 |
| llm | lgbm_lag | residual_binned | dynkin | 0.5868 [0.5631, 0.6105] | 0.000 |
| llm | lgbm_lag | residual_binned | blind_trust | 0.4389 [0.3981, 0.4797] | 0.000 |
| llm | lgbm_lag | residual_binned | fujii_yoshida | 0.6237 [0.6016, 0.6458] | 0.998 |
| llm | lgbm_lag | residual_binned | fujii_yoshida_refined | 0.6129 [0.5925, 0.6333] | 0.961 |
| llm | lgbm_lag | residual_binned | karisani_rosp | 0.6003 [0.5784, 0.6221] | 0.998 |
| llm | lgbm_lag | additive_binned | prophet_median_max | 0.5009 [0.4600, 0.5418] | 0.000 |
| llm | lgbm_lag | additive_binned | dynkin | 0.6022 [0.5759, 0.6285] | 0.000 |
| llm | lgbm_lag | additive_binned | blind_trust | 0.3891 [0.3696, 0.4085] | 0.000 |
| llm | lgbm_lag | additive_binned | fujii_yoshida | 0.6439 [0.6150, 0.6728] | 0.996 |
| llm | lgbm_lag | additive_binned | fujii_yoshida_refined | 0.6231 [0.5891, 0.6572] | 0.915 |
| llm | lgbm_lag | additive_binned | karisani_rosp | 0.6272 [0.5994, 0.6550] | 0.996 |

Distribution sources:
- manifold: residuals of pred_weak on training rows (value = pred x ratio, ratios pooled), 4400 rows; values truncated at the known cap 100
- manifold: residuals of pred_weak on training rows (value = pred x ratio, ratios per training decile of the prediction), 4400 rows; values truncated at the known cap 100
- manifold: residuals of pred_weak on training rows (value = pred + residual, residuals per training decile of the prediction), 4400 rows; values truncated at the known cap 100
- manifold: residuals of pred_provided on training rows (value = pred x ratio, ratios pooled), 4400 rows; values truncated at the known cap 100
- manifold: residuals of pred_provided on training rows (value = pred x ratio, ratios per training decile of the prediction), 4400 rows; values truncated at the known cap 100
- manifold: residuals of pred_provided on training rows (value = pred + residual, residuals per training decile of the prediction), 4400 rows; values truncated at the known cap 100
- llm: residuals of pred_weak on training rows (value = pred x ratio, ratios pooled), 24000 rows
- llm: residuals of pred_weak on training rows (value = pred x ratio, ratios per training decile of the prediction), 24000 rows
- llm: residuals of pred_weak on training rows (value = pred + residual, residuals per training decile of the prediction), 24000 rows
- llm: residuals of pred_lgbm on training rows (value = pred x ratio, ratios pooled), 24000 rows
- llm: residuals of pred_lgbm on training rows (value = pred x ratio, ratios per training decile of the prediction), 24000 rows
- llm: residuals of pred_lgbm on training rows (value = pred + residual, residuals per training decile of the prediction), 24000 rows
- llm: residuals of pred_lgbm_lag on training rows (value = pred x ratio, ratios pooled), 24000 rows
- llm: residuals of pred_lgbm_lag on training rows (value = pred x ratio, ratios per training decile of the prediction), 24000 rows
- llm: residuals of pred_lgbm_lag on training rows (value = pred + residual, residuals per training decile of the prediction), 24000 rows
