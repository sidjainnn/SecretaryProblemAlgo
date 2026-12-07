# Switch analysis, synthetic instances (seed 11)

n = 50, 20 instances per (generator, error level), 10 arrival sequences per instance per algorithm. Error levels [0.3, 0.7, 0.9, 1.5]. Rows: 14400 in `switch_log/sim_switch_analysis_11.csv`.
Numbers are descriptive Monte Carlo statistics; they are not worst-case bounds.

## All generators pooled

Switch report

| algorithm | runs | switch rate | top-10% trigger share | could-beat-ihat share |
|---|---|---|---|---|
| fujii_yoshida | 3600 | 0.612 | 0.131 | 0.121 |
| fujii_yoshida_refined | 3600 | 0.350 | 0.873 | 0.387 |
| karisani_rosp | 3600 | 0.621 | 0.120 | 0.103 |
| karisani_cosp | 3600 | 0.659 | 0.088 | 0.099 |

| algorithm | group | runs | mean ratio (95% CI) | mean ratio_without_switch (95% CI) | difference (95% CI) |
|---|---|---|---|---|---|
| fujii_yoshida | no switch | 1396 | 0.9153 [0.9064, 0.9242] | 0.9153 [0.9064, 0.9242] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida | switch, trigger top-10% | 289 | 0.5290 [0.4743, 0.5838] | 0.4399 [0.3945, 0.4852] | 0.0892 [0.0172, 0.1612] |
| fujii_yoshida | switch, trigger not top-10% | 1915 | 0.5851 [0.5658, 0.6044] | 0.7052 [0.6887, 0.7217] | -0.1201 [-0.1431, -0.0971] |
| fujii_yoshida | switch, trigger could beat ihat | 267 | 0.5199 [0.4643, 0.5756] | 0.3942 [0.3490, 0.4394] | 0.1257 [0.0571, 0.1944] |
| fujii_yoshida | switch, trigger could not beat ihat | 1937 | 0.5857 [0.5664, 0.6050] | 0.7084 [0.6921, 0.7248] | -0.1227 [-0.1459, -0.0995] |
| fujii_yoshida_refined | no switch | 2340 | 0.9237 [0.9172, 0.9301] | 0.9237 [0.9172, 0.9301] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida_refined | switch, trigger top-10% | 1100 | 0.4946 [0.4662, 0.5230] | 0.5107 [0.4874, 0.5341] | -0.0162 [-0.0498, 0.0174] |
| fujii_yoshida_refined | switch, trigger not top-10% | 160 | 0.5350 [0.4640, 0.6060] | 0.2002 [0.1894, 0.2110] | 0.3348 [0.2589, 0.4108] |
| fujii_yoshida_refined | switch, trigger could beat ihat | 487 | 0.5301 [0.4862, 0.5739] | 0.4108 [0.3739, 0.4476] | 0.1193 [0.0669, 0.1717] |
| fujii_yoshida_refined | switch, trigger could not beat ihat | 773 | 0.4806 [0.4477, 0.5135] | 0.5095 [0.4841, 0.5348] | -0.0288 [-0.0678, 0.0101] |
| karisani_rosp | no switch | 1366 | 0.9153 [0.9063, 0.9244] | 0.9153 [0.9063, 0.9244] | 0.0000 [0.0000, 0.0000] |
| karisani_rosp | switch, trigger top-10% | 268 | 0.4559 [0.4015, 0.5103] | 0.4637 [0.4181, 0.5093] | -0.0078 [-0.0818, 0.0662] |
| karisani_rosp | switch, trigger not top-10% | 1966 | 0.5124 [0.4956, 0.5292] | 0.7023 [0.6858, 0.7187] | -0.1899 [-0.2130, -0.1667] |
| karisani_rosp | switch, trigger could beat ihat | 229 | 0.4058 [0.3506, 0.4609] | 0.4084 [0.3596, 0.4572] | -0.0026 [-0.0737, 0.0685] |
| karisani_rosp | switch, trigger could not beat ihat | 2005 | 0.5170 [0.5002, 0.5339] | 0.7039 [0.6878, 0.7201] | -0.1869 [-0.2103, -0.1635] |
| karisani_cosp | no switch | 1226 | 0.9136 [0.9039, 0.9232] | 0.9136 [0.9039, 0.9232] | 0.0000 [0.0000, 0.0000] |
| karisani_cosp | switch, trigger top-10% | 209 | 0.3978 [0.3427, 0.4528] | 0.4958 [0.4434, 0.5482] | -0.0980 [-0.1626, -0.0334] |
| karisani_cosp | switch, trigger not top-10% | 2165 | 0.4905 [0.4769, 0.5042] | 0.7074 [0.6919, 0.7230] | -0.2169 [-0.2365, -0.1974] |
| karisani_cosp | switch, trigger could beat ihat | 236 | 0.4504 [0.3987, 0.5022] | 0.4119 [0.3631, 0.4607] | 0.0385 [-0.0267, 0.1038] |
| karisani_cosp | switch, trigger could not beat ihat | 2138 | 0.4859 [0.4721, 0.4996] | 0.7194 [0.7040, 0.7347] | -0.2335 [-0.2527, -0.2143] |

ratio = E[value]/v* for the run; ratio_without_switch = v(ihat)/v*, the outcome had the algorithm stayed in prediction mode. Difference = ratio - ratio_without_switch. CIs are over runs (runs on the same instance are not independent across instances; treat as descriptive).

## random_error

Switch report

| algorithm | runs | switch rate | top-10% trigger share | could-beat-ihat share |
|---|---|---|---|---|
| fujii_yoshida | 800 | 0.699 | 0.095 | 0.018 |
| fujii_yoshida_refined | 800 | 0.338 | 0.963 | 0.000 |
| karisani_rosp | 800 | 0.715 | 0.094 | 0.017 |
| karisani_cosp | 800 | 0.749 | 0.072 | 0.012 |

| algorithm | group | runs | mean ratio (95% CI) | mean ratio_without_switch (95% CI) | difference (95% CI) |
|---|---|---|---|---|---|
| fujii_yoshida | no switch | 241 | 0.9275 [0.9116, 0.9433] | 0.9275 [0.9116, 0.9433] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida | switch, trigger top-10% | 53 | 0.5488 [0.4234, 0.6743] | 0.8509 [0.7954, 0.9064] | -0.3020 [-0.4442, -0.1599] |
| fujii_yoshida | switch, trigger not top-10% | 506 | 0.6272 [0.5915, 0.6629] | 0.8528 [0.8366, 0.8690] | -0.2256 [-0.2637, -0.1874] |
| fujii_yoshida | switch, trigger could beat ihat | 10 | 0.4831 [0.1666, 0.7997] | 0.6720 [0.5107, 0.8332] | -0.1888 [-0.5385, 0.1609] |
| fujii_yoshida | switch, trigger could not beat ihat | 549 | 0.6223 [0.5877, 0.6569] | 0.8559 [0.8404, 0.8713] | -0.2336 [-0.2709, -0.1963] |
| fujii_yoshida_refined | no switch | 530 | 0.9220 [0.9104, 0.9336] | 0.9220 [0.9104, 0.9336] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida_refined | switch, trigger top-10% | 260 | 0.4566 [0.3987, 0.5145] | 0.8026 [0.7806, 0.8246] | -0.3460 [-0.3978, -0.2943] |
| fujii_yoshida_refined | switch, trigger not top-10% | 10 | 0.4959 [0.2029, 0.7888] | 0.2796 [0.2796, 0.2796] | 0.2162 [-0.0767, 0.5092] |
| fujii_yoshida_refined | switch, trigger could not beat ihat | 270 | 0.4580 [0.4013, 0.5147] | 0.7832 [0.7590, 0.8074] | -0.3252 [-0.3777, -0.2727] |
| karisani_rosp | no switch | 228 | 0.9269 [0.9106, 0.9432] | 0.9269 [0.9106, 0.9432] | 0.0000 [0.0000, 0.0000] |
| karisani_rosp | switch, trigger top-10% | 54 | 0.4309 [0.3140, 0.5477] | 0.8150 [0.7606, 0.8693] | -0.3841 [-0.5176, -0.2506] |
| karisani_rosp | switch, trigger not top-10% | 518 | 0.5299 [0.4978, 0.5620] | 0.8587 [0.8427, 0.8746] | -0.3287 [-0.3645, -0.2930] |
| karisani_rosp | switch, trigger could beat ihat | 10 | 0.2725 [-0.0025, 0.5475] | 0.6796 [0.5498, 0.8093] | -0.4070 [-0.7085, -0.1056] |
| karisani_rosp | switch, trigger could not beat ihat | 562 | 0.5250 [0.4937, 0.5562] | 0.8576 [0.8423, 0.8730] | -0.3327 [-0.3677, -0.2977] |
| karisani_cosp | no switch | 201 | 0.9364 [0.9213, 0.9515] | 0.9364 [0.9213, 0.9515] | 0.0000 [0.0000, 0.0000] |
| karisani_cosp | switch, trigger top-10% | 43 | 0.5024 [0.3885, 0.6164] | 0.7932 [0.7346, 0.8518] | -0.2908 [-0.4140, -0.1676] |
| karisani_cosp | switch, trigger not top-10% | 556 | 0.5351 [0.5083, 0.5620] | 0.8593 [0.8439, 0.8748] | -0.3242 [-0.3557, -0.2927] |
| karisani_cosp | switch, trigger could beat ihat | 7 | 0.4806 [0.1212, 0.8400] | 0.6908 [0.5651, 0.8165] | -0.2102 [-0.5544, 0.1339] |
| karisani_cosp | switch, trigger could not beat ihat | 592 | 0.5334 [0.5072, 0.5597] | 0.8565 [0.8415, 0.8716] | -0.3231 [-0.3538, -0.2925] |

ratio = E[value]/v* for the run; ratio_without_switch = v(ihat)/v*, the outcome had the algorithm stayed in prediction mode. Difference = ratio - ratio_without_switch. CIs are over runs (runs on the same instance are not independent across instances; treat as descriptive).

## heavy_tailed

Switch report

| algorithm | runs | switch rate | top-10% trigger share | could-beat-ihat share |
|---|---|---|---|---|
| fujii_yoshida | 800 | 0.680 | 0.085 | 0.024 |
| fujii_yoshida_refined | 800 | 0.237 | 0.947 | 0.053 |
| karisani_rosp | 800 | 0.688 | 0.098 | 0.020 |
| karisani_cosp | 800 | 0.748 | 0.069 | 0.015 |

| algorithm | group | runs | mean ratio (95% CI) | mean ratio_without_switch (95% CI) | difference (95% CI) |
|---|---|---|---|---|---|
| fujii_yoshida | no switch | 256 | 0.9665 [0.9543, 0.9787] | 0.9665 [0.9543, 0.9787] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida | switch, trigger top-10% | 46 | 0.4272 [0.3027, 0.5517] | 0.9048 [0.8540, 0.9556] | -0.4776 [-0.6025, -0.3528] |
| fujii_yoshida | switch, trigger not top-10% | 498 | 0.5154 [0.4770, 0.5537] | 0.8485 [0.8293, 0.8676] | -0.3331 [-0.3737, -0.2926] |
| fujii_yoshida | switch, trigger could beat ihat | 13 | 0.4685 [0.2147, 0.7222] | 0.8706 [0.7740, 0.9672] | -0.4022 [-0.6273, -0.1770] |
| fujii_yoshida | switch, trigger could not beat ihat | 531 | 0.5089 [0.4718, 0.5459] | 0.8528 [0.8344, 0.8712] | -0.3439 [-0.3832, -0.3046] |
| fujii_yoshida_refined | no switch | 610 | 0.9262 [0.9142, 0.9381] | 0.9262 [0.9142, 0.9381] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida_refined | switch, trigger top-10% | 180 | 0.5074 [0.4381, 0.5767] | 0.7933 [0.7572, 0.8294] | -0.2859 [-0.3464, -0.2254] |
| fujii_yoshida_refined | switch, trigger not top-10% | 10 | 0.1853 [-0.0578, 0.4283] | 0.3818 [0.3818, 0.3818] | -0.1965 [-0.4395, 0.0466] |
| fujii_yoshida_refined | switch, trigger could beat ihat | 10 | 0.8000 [0.5387, 1.0613] | 1.0000 [1.0000, 1.0000] | -0.2000 [-0.4613, 0.0613] |
| fujii_yoshida_refined | switch, trigger could not beat ihat | 180 | 0.4733 [0.4042, 0.5424] | 0.7590 [0.7212, 0.7968] | -0.2857 [-0.3460, -0.2254] |
| karisani_rosp | no switch | 250 | 0.9729 [0.9618, 0.9840] | 0.9729 [0.9618, 0.9840] | 0.0000 [0.0000, 0.0000] |
| karisani_rosp | switch, trigger top-10% | 54 | 0.4165 [0.3028, 0.5303] | 0.8581 [0.8060, 0.9103] | -0.4416 [-0.5732, -0.3100] |
| karisani_rosp | switch, trigger not top-10% | 496 | 0.4539 [0.4211, 0.4867] | 0.8508 [0.8317, 0.8699] | -0.3969 [-0.4370, -0.3569] |
| karisani_rosp | switch, trigger could beat ihat | 11 | 0.5585 [0.2874, 0.8296] | 0.8537 [0.7551, 0.9523] | -0.2952 [-0.5954, 0.0050] |
| karisani_rosp | switch, trigger could not beat ihat | 539 | 0.4480 [0.4162, 0.4798] | 0.8515 [0.8333, 0.8697] | -0.4035 [-0.4422, -0.3648] |
| karisani_cosp | no switch | 202 | 0.9951 [0.9922, 0.9981] | 0.9951 [0.9922, 0.9981] | 0.0000 [0.0000, 0.0000] |
| karisani_cosp | switch, trigger top-10% | 41 | 0.4742 [0.3674, 0.5810] | 0.8720 [0.8193, 0.9247] | -0.3978 [-0.5061, -0.2894] |
| karisani_cosp | switch, trigger not top-10% | 557 | 0.4546 [0.4295, 0.4797] | 0.8524 [0.8346, 0.8702] | -0.3979 [-0.4286, -0.3671] |
| karisani_cosp | switch, trigger could beat ihat | 9 | 0.3240 [0.0064, 0.6416] | 0.7230 [0.6149, 0.8311] | -0.3990 [-0.6805, -0.1176] |
| karisani_cosp | switch, trigger could not beat ihat | 589 | 0.4579 [0.4335, 0.4823] | 0.8558 [0.8387, 0.8729] | -0.3978 [-0.4276, -0.3681] |

ratio = E[value]/v* for the run; ratio_without_switch = v(ihat)/v*, the outcome had the algorithm stayed in prediction mode. Difference = ratio - ratio_without_switch. CIs are over runs (runs on the same instance are not independent across instances; treat as descriptive).

## hard_underpredicted_best

Switch report

| algorithm | runs | switch rate | top-10% trigger share | could-beat-ihat share |
|---|---|---|---|---|
| fujii_yoshida | 600 | 0.667 | 0.367 | 0.150 |
| fujii_yoshida_refined | 600 | 0.667 | 1.000 | 0.537 |
| karisani_rosp | 600 | 0.667 | 0.305 | 0.120 |
| karisani_cosp | 600 | 0.667 | 0.177 | 0.100 |

| algorithm | group | runs | mean ratio (95% CI) | mean ratio_without_switch (95% CI) | difference (95% CI) |
|---|---|---|---|---|---|
| fujii_yoshida | no switch | 200 | 0.5390 [0.5390, 0.5390] | 0.5390 [0.5390, 0.5390] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida | switch, trigger top-10% | 147 | 0.5476 [0.4683, 0.6269] | 0.1311 [0.1214, 0.1408] | 0.4165 [0.3367, 0.4963] |
| fujii_yoshida | switch, trigger not top-10% | 253 | 0.3869 [0.3309, 0.4430] | 0.1051 [0.0976, 0.1127] | 0.2818 [0.2253, 0.3384] |
| fujii_yoshida | switch, trigger could beat ihat | 60 | 0.2333 [0.1254, 0.3413] | 0.1436 [0.1296, 0.1576] | 0.0897 [-0.0144, 0.1939] |
| fujii_yoshida | switch, trigger could not beat ihat | 340 | 0.4835 [0.4333, 0.5338] | 0.1096 [0.1030, 0.1161] | 0.3740 [0.3236, 0.4244] |
| fujii_yoshida_refined | no switch | 200 | 0.5390 [0.5390, 0.5390] | 0.5390 [0.5390, 0.5390] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida_refined | switch, trigger top-10% | 400 | 0.4569 [0.4102, 0.5037] | 0.1147 [0.1086, 0.1207] | 0.3423 [0.2957, 0.3889] |
| fujii_yoshida_refined | switch, trigger could beat ihat | 215 | 0.4512 [0.3845, 0.5178] | 0.1178 [0.1095, 0.1261] | 0.3333 [0.2665, 0.4002] |
| fujii_yoshida_refined | switch, trigger could not beat ihat | 185 | 0.4636 [0.3984, 0.5288] | 0.1110 [0.1020, 0.1199] | 0.3526 [0.2883, 0.4170] |
| karisani_rosp | no switch | 200 | 0.5390 [0.5390, 0.5390] | 0.5390 [0.5390, 0.5390] | 0.0000 [0.0000, 0.0000] |
| karisani_rosp | switch, trigger top-10% | 122 | 0.4831 [0.3976, 0.5685] | 0.1360 [0.1256, 0.1464] | 0.3470 [0.2607, 0.4334] |
| karisani_rosp | switch, trigger not top-10% | 278 | 0.4517 [0.3985, 0.5048] | 0.1053 [0.0981, 0.1125] | 0.3464 [0.2933, 0.3994] |
| karisani_rosp | switch, trigger could beat ihat | 48 | 0.0833 [0.0043, 0.1623] | 0.1457 [0.1303, 0.1610] | -0.0623 [-0.1401, 0.0155] |
| karisani_rosp | switch, trigger could not beat ihat | 352 | 0.5128 [0.4650, 0.5605] | 0.1104 [0.1040, 0.1169] | 0.4023 [0.3549, 0.4498] |
| karisani_cosp | no switch | 200 | 0.5390 [0.5390, 0.5390] | 0.5390 [0.5390, 0.5390] | 0.0000 [0.0000, 0.0000] |
| karisani_cosp | switch, trigger top-10% | 71 | 0.2069 [0.1170, 0.2968] | 0.1295 [0.1154, 0.1436] | 0.0774 [-0.0147, 0.1694] |
| karisani_cosp | switch, trigger not top-10% | 329 | 0.3437 [0.3005, 0.3870] | 0.1115 [0.1048, 0.1182] | 0.2323 [0.1892, 0.2753] |
| karisani_cosp | switch, trigger could beat ihat | 40 | 0.0500 [-0.0184, 0.1184] | 0.1364 [0.1181, 0.1546] | -0.0864 [-0.1543, -0.0184] |
| karisani_cosp | switch, trigger could not beat ihat | 360 | 0.3494 [0.3075, 0.3913] | 0.1123 [0.1058, 0.1187] | 0.2371 [0.1953, 0.2789] |

ratio = E[value]/v* for the run; ratio_without_switch = v(ihat)/v*, the outcome had the algorithm stayed in prediction mode. Difference = ratio - ratio_without_switch. CIs are over runs (runs on the same instance are not independent across instances; treat as descriptive).

## fy_adversarial

Switch report

| algorithm | runs | switch rate | top-10% trigger share | could-beat-ihat share |
|---|---|---|---|---|
| fujii_yoshida | 600 | 0.667 | 0.107 | 0.460 |
| fujii_yoshida_refined | 600 | 0.667 | 0.650 | 0.655 |
| karisani_rosp | 600 | 0.667 | 0.095 | 0.400 |
| karisani_cosp | 600 | 0.667 | 0.135 | 0.450 |

| algorithm | group | runs | mean ratio (95% CI) | mean ratio_without_switch (95% CI) | difference (95% CI) |
|---|---|---|---|---|---|
| fujii_yoshida | no switch | 200 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida | switch, trigger top-10% | 43 | 0.5501 [0.4069, 0.6933] | 0.4913 [0.3662, 0.6164] | 0.0588 [-0.1213, 0.2389] |
| fujii_yoshida | switch, trigger not top-10% | 357 | 0.5705 [0.5256, 0.6155] | 0.4727 [0.4304, 0.5151] | 0.0978 [0.0343, 0.1613] |
| fujii_yoshida | switch, trigger could beat ihat | 184 | 0.6190 [0.5561, 0.6820] | 0.4272 [0.3698, 0.4845] | 0.1919 [0.1046, 0.2792] |
| fujii_yoshida | switch, trigger could not beat ihat | 216 | 0.5252 [0.4670, 0.5833] | 0.5153 [0.4598, 0.5707] | 0.0099 [-0.0707, 0.0905] |
| fujii_yoshida_refined | no switch | 200 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida_refined | switch, trigger top-10% | 260 | 0.5816 [0.5229, 0.6404] | 0.6326 [0.5803, 0.6849] | -0.0510 [-0.1244, 0.0224] |
| fujii_yoshida_refined | switch, trigger not top-10% | 140 | 0.5628 [0.4876, 0.6380] | 0.1815 [0.1734, 0.1897] | 0.3813 [0.3024, 0.4602] |
| fujii_yoshida_refined | switch, trigger could beat ihat | 262 | 0.5845 [0.5261, 0.6429] | 0.6287 [0.5765, 0.6808] | -0.0442 [-0.1176, 0.0293] |
| fujii_yoshida_refined | switch, trigger could not beat ihat | 138 | 0.5571 [0.4813, 0.6330] | 0.1825 [0.1744, 0.1907] | 0.3746 [0.2951, 0.4541] |
| karisani_rosp | no switch | 200 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0000 [0.0000, 0.0000] |
| karisani_rosp | switch, trigger top-10% | 38 | 0.4602 [0.3220, 0.5984] | 0.4562 [0.3290, 0.5834] | 0.0041 [-0.1914, 0.1995] |
| karisani_rosp | switch, trigger not top-10% | 362 | 0.5046 [0.4621, 0.5471] | 0.4767 [0.4344, 0.5190] | 0.0279 [-0.0353, 0.0911] |
| karisani_rosp | switch, trigger could beat ihat | 160 | 0.5003 [0.4366, 0.5641] | 0.4397 [0.3780, 0.5013] | 0.0607 [-0.0322, 0.1535] |
| karisani_rosp | switch, trigger could not beat ihat | 240 | 0.5004 [0.4476, 0.5531] | 0.4981 [0.4455, 0.5507] | 0.0023 [-0.0764, 0.0809] |
| karisani_cosp | no switch | 200 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0000 [0.0000, 0.0000] |
| karisani_cosp | switch, trigger top-10% | 54 | 0.5074 [0.3980, 0.6168] | 0.4549 [0.3463, 0.5635] | 0.0525 [-0.0912, 0.1962] |
| karisani_cosp | switch, trigger not top-10% | 346 | 0.5613 [0.5235, 0.5991] | 0.4778 [0.4346, 0.5210] | 0.0835 [0.0255, 0.1415] |
| karisani_cosp | switch, trigger could beat ihat | 180 | 0.5446 [0.4896, 0.5995] | 0.4468 [0.3878, 0.5057] | 0.0978 [0.0180, 0.1776] |
| karisani_cosp | switch, trigger could not beat ihat | 220 | 0.5618 [0.5145, 0.6091] | 0.4976 [0.4430, 0.5522] | 0.0642 [-0.0086, 0.1370] |

ratio = E[value]/v* for the run; ratio_without_switch = v(ihat)/v*, the outcome had the algorithm stayed in prediction mode. Difference = ratio - ratio_without_switch. CIs are over runs (runs on the same instance are not independent across instances; treat as descriptive).

## irrelevant_bad_prediction

Switch report

| algorithm | runs | switch rate | top-10% trigger share | could-beat-ihat share |
|---|---|---|---|---|
| fujii_yoshida | 800 | 0.376 | 0.000 | 0.000 |
| fujii_yoshida_refined | 800 | 0.000 | n/a | n/a |
| karisani_rosp | 800 | 0.390 | 0.000 | 0.000 |
| karisani_cosp | 800 | 0.471 | 0.000 | 0.000 |

| algorithm | group | runs | mean ratio (95% CI) | mean ratio_without_switch (95% CI) | difference (95% CI) |
|---|---|---|---|---|---|
| fujii_yoshida | no switch | 499 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0000 [0.0000, 0.0000] |
| fujii_yoshida | switch, trigger not top-10% | 301 | 0.8135 [0.7791, 0.8480] | 1.0000 [1.0000, 1.0000] | -0.1865 [-0.2209, -0.1520] |
| fujii_yoshida | switch, trigger could not beat ihat | 301 | 0.8135 [0.7791, 0.8480] | 1.0000 [1.0000, 1.0000] | -0.1865 [-0.2209, -0.1520] |
| fujii_yoshida_refined | no switch | 800 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0000 [0.0000, 0.0000] |
| karisani_rosp | no switch | 488 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0000 [0.0000, 0.0000] |
| karisani_rosp | switch, trigger not top-10% | 312 | 0.6395 [0.6126, 0.6663] | 1.0000 [1.0000, 1.0000] | -0.3605 [-0.3874, -0.3337] |
| karisani_rosp | switch, trigger could not beat ihat | 312 | 0.6395 [0.6126, 0.6663] | 1.0000 [1.0000, 1.0000] | -0.3605 [-0.3874, -0.3337] |
| karisani_cosp | no switch | 423 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0000 [0.0000, 0.0000] |
| karisani_cosp | switch, trigger not top-10% | 377 | 0.5409 [0.5247, 0.5571] | 1.0000 [1.0000, 1.0000] | -0.4591 [-0.4753, -0.4429] |
| karisani_cosp | switch, trigger could not beat ihat | 377 | 0.5409 [0.5247, 0.5571] | 1.0000 [1.0000, 1.0000] | -0.4591 [-0.4753, -0.4429] |

ratio = E[value]/v* for the run; ratio_without_switch = v(ihat)/v*, the outcome had the algorithm stayed in prediction mode. Difference = ratio - ratio_without_switch. CIs are over runs (runs on the same instance are not independent across instances; treat as descriptive).

## Mean ratio by generator, error level and algorithm

| generator (error level) | algorithm | runs | switch rate | mean ratio | mean ratio_without_switch |
|---|---|---|---|---|---|
| fy_adversarial(err=0.3) | fujii_yoshida | 200 | 0.000 | 1.0000 | 1.0000 |
| fy_adversarial(err=0.3) | fujii_yoshida_refined | 200 | 0.000 | 1.0000 | 1.0000 |
| fy_adversarial(err=0.3) | karisani_cosp | 200 | 0.000 | 1.0000 | 1.0000 |
| fy_adversarial(err=0.3) | karisani_rosp | 200 | 0.000 | 1.0000 | 1.0000 |
| fy_adversarial(err=0.7) | fujii_yoshida | 200 | 1.000 | 0.5625 | 0.8053 |
| fy_adversarial(err=0.7) | fujii_yoshida_refined | 200 | 1.000 | 0.5901 | 0.8053 |
| fy_adversarial(err=0.7) | karisani_cosp | 200 | 1.000 | 0.5674 | 0.8053 |
| fy_adversarial(err=0.7) | karisani_rosp | 200 | 1.000 | 0.4706 | 0.8053 |
| fy_adversarial(err=0.9) | fujii_yoshida | 200 | 1.000 | 0.5742 | 0.1442 |
| fy_adversarial(err=0.9) | fujii_yoshida_refined | 200 | 1.000 | 0.5600 | 0.1442 |
| fy_adversarial(err=0.9) | karisani_cosp | 200 | 1.000 | 0.5407 | 0.1442 |
| fy_adversarial(err=0.9) | karisani_rosp | 200 | 1.000 | 0.5302 | 0.1442 |
| hard_underpredicted_best(err=0.3) | fujii_yoshida | 200 | 0.000 | 0.5390 | 0.5390 |
| hard_underpredicted_best(err=0.3) | fujii_yoshida_refined | 200 | 0.000 | 0.5390 | 0.5390 |
| hard_underpredicted_best(err=0.3) | karisani_cosp | 200 | 0.000 | 0.5390 | 0.5390 |
| hard_underpredicted_best(err=0.3) | karisani_rosp | 200 | 0.000 | 0.5390 | 0.5390 |
| hard_underpredicted_best(err=0.7) | fujii_yoshida | 200 | 1.000 | 0.4658 | 0.1766 |
| hard_underpredicted_best(err=0.7) | fujii_yoshida_refined | 200 | 1.000 | 0.5012 | 0.1766 |
| hard_underpredicted_best(err=0.7) | karisani_cosp | 200 | 1.000 | 0.3438 | 0.1766 |
| hard_underpredicted_best(err=0.7) | karisani_rosp | 200 | 1.000 | 0.4836 | 0.1766 |
| hard_underpredicted_best(err=0.9) | fujii_yoshida | 200 | 1.000 | 0.4262 | 0.0527 |
| hard_underpredicted_best(err=0.9) | fujii_yoshida_refined | 200 | 1.000 | 0.4126 | 0.0527 |
| hard_underpredicted_best(err=0.9) | karisani_cosp | 200 | 1.000 | 0.2951 | 0.0527 |
| hard_underpredicted_best(err=0.9) | karisani_rosp | 200 | 1.000 | 0.4389 | 0.0527 |
| heavy_tailed(err=0.3) | fujii_yoshida | 200 | 0.000 | 0.9951 | 0.9951 |
| heavy_tailed(err=0.3) | fujii_yoshida_refined | 200 | 0.000 | 0.9951 | 0.9951 |
| heavy_tailed(err=0.3) | karisani_cosp | 200 | 0.000 | 0.9951 | 0.9951 |
| heavy_tailed(err=0.3) | karisani_rosp | 200 | 0.000 | 0.9951 | 0.9951 |
| heavy_tailed(err=0.7) | fujii_yoshida | 200 | 0.810 | 0.5942 | 0.8552 |
| heavy_tailed(err=0.7) | fujii_yoshida_refined | 200 | 0.100 | 0.8295 | 0.8552 |
| heavy_tailed(err=0.7) | karisani_cosp | 200 | 0.990 | 0.4581 | 0.8552 |
| heavy_tailed(err=0.7) | karisani_rosp | 200 | 0.840 | 0.5570 | 0.8552 |
| heavy_tailed(err=0.9) | fujii_yoshida | 200 | 0.915 | 0.5253 | 0.9312 |
| heavy_tailed(err=0.9) | fujii_yoshida_refined | 200 | 0.150 | 0.8817 | 0.9312 |
| heavy_tailed(err=0.9) | karisani_cosp | 200 | 1.000 | 0.4714 | 0.9312 |
| heavy_tailed(err=0.9) | karisani_rosp | 200 | 0.940 | 0.4549 | 0.9312 |
| heavy_tailed(err=1.5) | fujii_yoshida | 200 | 0.995 | 0.5040 | 0.7763 |
| heavy_tailed(err=1.5) | fujii_yoshida_refined | 200 | 0.700 | 0.5844 | 0.7763 |
| heavy_tailed(err=1.5) | karisani_cosp | 200 | 1.000 | 0.4437 | 0.7763 |
| heavy_tailed(err=1.5) | karisani_rosp | 200 | 0.970 | 0.4472 | 0.7763 |
| irrelevant_bad_prediction(err=0.3) | fujii_yoshida | 200 | 0.000 | 1.0000 | 1.0000 |
| irrelevant_bad_prediction(err=0.3) | fujii_yoshida_refined | 200 | 0.000 | 1.0000 | 1.0000 |
| irrelevant_bad_prediction(err=0.3) | karisani_cosp | 200 | 0.000 | 1.0000 | 1.0000 |
| irrelevant_bad_prediction(err=0.3) | karisani_rosp | 200 | 0.000 | 1.0000 | 1.0000 |
| irrelevant_bad_prediction(err=0.7) | fujii_yoshida | 200 | 0.490 | 0.9072 | 1.0000 |
| irrelevant_bad_prediction(err=0.7) | fujii_yoshida_refined | 200 | 0.000 | 1.0000 | 1.0000 |
| irrelevant_bad_prediction(err=0.7) | karisani_cosp | 200 | 0.640 | 0.7144 | 1.0000 |
| irrelevant_bad_prediction(err=0.7) | karisani_rosp | 200 | 0.470 | 0.8295 | 1.0000 |
| irrelevant_bad_prediction(err=0.9) | fujii_yoshida | 200 | 0.500 | 0.9131 | 1.0000 |
| irrelevant_bad_prediction(err=0.9) | fujii_yoshida_refined | 200 | 0.000 | 1.0000 | 1.0000 |
| irrelevant_bad_prediction(err=0.9) | karisani_cosp | 200 | 0.650 | 0.6943 | 1.0000 |
| irrelevant_bad_prediction(err=0.9) | karisani_rosp | 200 | 0.545 | 0.8052 | 1.0000 |
| irrelevant_bad_prediction(err=1.5) | fujii_yoshida | 200 | 0.515 | 0.8990 | 1.0000 |
| irrelevant_bad_prediction(err=1.5) | fujii_yoshida_refined | 200 | 0.000 | 1.0000 | 1.0000 |
| irrelevant_bad_prediction(err=1.5) | karisani_cosp | 200 | 0.595 | 0.7258 | 1.0000 |
| irrelevant_bad_prediction(err=1.5) | karisani_rosp | 200 | 0.545 | 0.8028 | 1.0000 |
| random_error(err=0.3) | fujii_yoshida | 200 | 0.000 | 0.9361 | 0.9361 |
| random_error(err=0.3) | fujii_yoshida_refined | 200 | 0.000 | 0.9361 | 0.9361 |
| random_error(err=0.3) | karisani_cosp | 200 | 0.000 | 0.9361 | 0.9361 |
| random_error(err=0.3) | karisani_rosp | 200 | 0.000 | 0.9361 | 0.9361 |
| random_error(err=0.7) | fujii_yoshida | 200 | 0.830 | 0.6942 | 0.8746 |
| random_error(err=0.7) | fujii_yoshida_refined | 200 | 0.200 | 0.7876 | 0.8746 |
| random_error(err=0.7) | karisani_cosp | 200 | 0.995 | 0.5328 | 0.8746 |
| random_error(err=0.7) | karisani_rosp | 200 | 0.895 | 0.5539 | 0.8746 |
| random_error(err=0.9) | fujii_yoshida | 200 | 0.980 | 0.6503 | 0.8661 |
| random_error(err=0.9) | fujii_yoshida_refined | 200 | 0.350 | 0.7523 | 0.8661 |
| random_error(err=0.9) | karisani_cosp | 200 | 1.000 | 0.5165 | 0.8661 |
| random_error(err=0.9) | karisani_rosp | 200 | 0.970 | 0.5430 | 0.8661 |
| random_error(err=1.5) | fujii_yoshida | 200 | 0.985 | 0.5694 | 0.8239 |
| random_error(err=1.5) | fujii_yoshida_refined | 200 | 0.800 | 0.5856 | 0.8239 |
| random_error(err=1.5) | karisani_cosp | 200 | 1.000 | 0.5514 | 0.8239 |
| random_error(err=1.5) | karisani_rosp | 200 | 0.995 | 0.5124 | 0.8239 |
