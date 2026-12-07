# Prophet and learning-augmented algorithms, stochastic benchmark (seed 17)

n = 50, 3000 draws of (values, arrival times) per row. E[max] by numerical integration of 1 - prod_i F_i(x). CIs cover sampling noise in E[ALG] only.

Stochastic benchmark: E[ALG]/E[max] (not a worst-case competitive ratio)

| family | algorithm | E[ALG]/E[max] (95% CI) | samples | switch rate |
|---|---|---|---|---|
| stochastic_from_dists(n=50,err=0.1,point=mean) | prophet_median_max | 0.5188 [0.4999, 0.5378] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.1,point=mean) | dynkin | 0.6041 [0.5877, 0.6204] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.1,point=mean) | blind_trust | 0.9470 [0.9436, 0.9503] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.1,point=mean) | fujii_yoshida | 0.9470 [0.9436, 0.9503] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.1,point=mean) | fujii_yoshida_refined | 0.9470 [0.9436, 0.9503] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.1,point=mean) | karisani_rosp | 0.9470 [0.9436, 0.9503] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.1,point=mean) | karisani_cosp | 0.9470 [0.9436, 0.9503] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.25,point=mean) | prophet_median_max | 0.5669 [0.5469, 0.5870] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.25,point=mean) | dynkin | 0.5910 [0.5745, 0.6075] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.25,point=mean) | blind_trust | 0.8025 [0.7951, 0.8099] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.25,point=mean) | fujii_yoshida | 0.7258 [0.7130, 0.7385] | 3000 | 0.505 |
| stochastic_from_dists(n=50,err=0.25,point=mean) | fujii_yoshida_refined | 0.8011 [0.7932, 0.8090] | 3000 | 0.027 |
| stochastic_from_dists(n=50,err=0.25,point=mean) | karisani_rosp | 0.6930 [0.6804, 0.7056] | 3000 | 0.529 |
| stochastic_from_dists(n=50,err=0.25,point=mean) | karisani_cosp | 0.6252 [0.6114, 0.6390] | 3000 | 0.758 |
| stochastic_from_dists(n=50,err=0.5,point=mean) | prophet_median_max | 0.5963 [0.5742, 0.6184] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.5,point=mean) | dynkin | 0.5447 [0.5272, 0.5621] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.5,point=mean) | blind_trust | 0.5612 [0.5504, 0.5721] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.5,point=mean) | fujii_yoshida | 0.5912 [0.5748, 0.6076] | 3000 | 0.935 |
| stochastic_from_dists(n=50,err=0.5,point=mean) | fujii_yoshida_refined | 0.5884 [0.5752, 0.6017] | 3000 | 0.258 |
| stochastic_from_dists(n=50,err=0.5,point=mean) | karisani_rosp | 0.5632 [0.5472, 0.5793] | 3000 | 0.940 |
| stochastic_from_dists(n=50,err=0.5,point=mean) | karisani_cosp | 0.5414 [0.5253, 0.5576] | 3000 | 1.000 |
| stochastic_from_dists(n=50,err=0.75,point=mean) | prophet_median_max | 0.6170 [0.5923, 0.6417] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.75,point=mean) | dynkin | 0.5328 [0.5133, 0.5522] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.75,point=mean) | blind_trust | 0.3790 [0.3676, 0.3904] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.75,point=mean) | fujii_yoshida | 0.5540 [0.5360, 0.5721] | 3000 | 0.976 |
| stochastic_from_dists(n=50,err=0.75,point=mean) | fujii_yoshida_refined | 0.5225 [0.5044, 0.5407] | 3000 | 0.511 |
| stochastic_from_dists(n=50,err=0.75,point=mean) | karisani_rosp | 0.5354 [0.5174, 0.5535] | 3000 | 0.976 |
| stochastic_from_dists(n=50,err=0.75,point=mean) | karisani_cosp | 0.5261 [0.5077, 0.5446] | 3000 | 1.000 |
| stochastic_from_dists(n=50,err=1.0,point=mean) | prophet_median_max | 0.6576 [0.6298, 0.6855] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.0,point=mean) | dynkin | 0.4792 [0.4594, 0.4991] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.0,point=mean) | blind_trust | 0.3141 [0.3004, 0.3279] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.0,point=mean) | fujii_yoshida | 0.4931 [0.4739, 0.5124] | 3000 | 0.984 |
| stochastic_from_dists(n=50,err=1.0,point=mean) | fujii_yoshida_refined | 0.4834 [0.4633, 0.5034] | 3000 | 0.645 |
| stochastic_from_dists(n=50,err=1.0,point=mean) | karisani_rosp | 0.4802 [0.4613, 0.4991] | 3000 | 0.984 |
| stochastic_from_dists(n=50,err=1.0,point=mean) | karisani_cosp | 0.4712 [0.4525, 0.4899] | 3000 | 1.000 |
| stochastic_from_dists(n=50,err=1.5,point=mean) | prophet_median_max | 0.7109 [0.6730, 0.7487] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.5,point=mean) | dynkin | 0.4653 [0.4370, 0.4936] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.5,point=mean) | blind_trust | 0.1498 [0.1360, 0.1636] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.5,point=mean) | fujii_yoshida | 0.4738 [0.4451, 0.5024] | 3000 | 0.994 |
| stochastic_from_dists(n=50,err=1.5,point=mean) | fujii_yoshida_refined | 0.4933 [0.4650, 0.5215] | 3000 | 0.854 |
| stochastic_from_dists(n=50,err=1.5,point=mean) | karisani_rosp | 0.4677 [0.4394, 0.4959] | 3000 | 0.994 |
| stochastic_from_dists(n=50,err=1.5,point=mean) | karisani_cosp | 0.4568 [0.4295, 0.4841] | 3000 | 1.000 |
| stochastic_from_dists(n=50,err=0.1,point=median) | prophet_median_max | 0.5305 [0.5116, 0.5494] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.1,point=median) | dynkin | 0.5967 [0.5800, 0.6133] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.1,point=median) | blind_trust | 0.9409 [0.9375, 0.9443] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.1,point=median) | fujii_yoshida | 0.9409 [0.9375, 0.9443] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.1,point=median) | fujii_yoshida_refined | 0.9409 [0.9375, 0.9443] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.1,point=median) | karisani_rosp | 0.9409 [0.9375, 0.9443] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.1,point=median) | karisani_cosp | 0.9409 [0.9375, 0.9443] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.25,point=median) | prophet_median_max | 0.5239 [0.5040, 0.5439] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.25,point=median) | dynkin | 0.5856 [0.5691, 0.6021] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.25,point=median) | blind_trust | 0.7566 [0.7497, 0.7636] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.25,point=median) | fujii_yoshida | 0.6951 [0.6830, 0.7072] | 3000 | 0.415 |
| stochastic_from_dists(n=50,err=0.25,point=median) | fujii_yoshida_refined | 0.7562 [0.7488, 0.7636] | 3000 | 0.023 |
| stochastic_from_dists(n=50,err=0.25,point=median) | karisani_rosp | 0.6756 [0.6635, 0.6877] | 3000 | 0.439 |
| stochastic_from_dists(n=50,err=0.25,point=median) | karisani_cosp | 0.6230 [0.6096, 0.6364] | 3000 | 0.660 |
| stochastic_from_dists(n=50,err=0.5,point=median) | prophet_median_max | 0.5810 [0.5590, 0.6030] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.5,point=median) | dynkin | 0.5505 [0.5332, 0.5677] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.5,point=median) | blind_trust | 0.5409 [0.5307, 0.5511] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.5,point=median) | fujii_yoshida | 0.5807 [0.5648, 0.5966] | 3000 | 0.899 |
| stochastic_from_dists(n=50,err=0.5,point=median) | fujii_yoshida_refined | 0.5643 [0.5517, 0.5769] | 3000 | 0.216 |
| stochastic_from_dists(n=50,err=0.5,point=median) | karisani_rosp | 0.5592 [0.5436, 0.5748] | 3000 | 0.905 |
| stochastic_from_dists(n=50,err=0.5,point=median) | karisani_cosp | 0.5411 [0.5250, 0.5573] | 3000 | 0.999 |
| stochastic_from_dists(n=50,err=0.75,point=median) | prophet_median_max | 0.6300 [0.6050, 0.6551] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.75,point=median) | dynkin | 0.5234 [0.5043, 0.5426] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.75,point=median) | blind_trust | 0.3857 [0.3734, 0.3980] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.75,point=median) | fujii_yoshida | 0.5330 [0.5152, 0.5509] | 3000 | 0.955 |
| stochastic_from_dists(n=50,err=0.75,point=median) | fujii_yoshida_refined | 0.4916 [0.4740, 0.5092] | 3000 | 0.534 |
| stochastic_from_dists(n=50,err=0.75,point=median) | karisani_rosp | 0.5191 [0.5014, 0.5369] | 3000 | 0.957 |
| stochastic_from_dists(n=50,err=0.75,point=median) | karisani_cosp | 0.5193 [0.5014, 0.5373] | 3000 | 1.000 |
| stochastic_from_dists(n=50,err=1.0,point=median) | prophet_median_max | 0.6635 [0.6339, 0.6932] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.0,point=median) | dynkin | 0.5151 [0.4914, 0.5389] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.0,point=median) | blind_trust | 0.2452 [0.2341, 0.2563] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.0,point=median) | fujii_yoshida | 0.5169 [0.4954, 0.5385] | 3000 | 0.976 |
| stochastic_from_dists(n=50,err=1.0,point=median) | fujii_yoshida_refined | 0.4990 [0.4770, 0.5210] | 3000 | 0.803 |
| stochastic_from_dists(n=50,err=1.0,point=median) | karisani_rosp | 0.5101 [0.4877, 0.5324] | 3000 | 0.977 |
| stochastic_from_dists(n=50,err=1.0,point=median) | karisani_cosp | 0.5000 [0.4773, 0.5228] | 3000 | 1.000 |
| stochastic_from_dists(n=50,err=1.5,point=median) | prophet_median_max | 0.6963 [0.6551, 0.7374] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.5,point=median) | dynkin | 0.4658 [0.4325, 0.4991] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.5,point=median) | blind_trust | 0.1743 [0.1611, 0.1876] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.5,point=median) | fujii_yoshida | 0.4687 [0.4357, 0.5017] | 3000 | 0.982 |
| stochastic_from_dists(n=50,err=1.5,point=median) | fujii_yoshida_refined | 0.4602 [0.4282, 0.4922] | 3000 | 0.910 |
| stochastic_from_dists(n=50,err=1.5,point=median) | karisani_rosp | 0.4634 [0.4305, 0.4963] | 3000 | 0.984 |
| stochastic_from_dists(n=50,err=1.5,point=median) | karisani_cosp | 0.4598 [0.4277, 0.4918] | 3000 | 1.000 |
| stochastic_from_dists(n=50,err=0.1,point=sample) | prophet_median_max | 0.5049 [0.4861, 0.5238] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.1,point=sample) | dynkin | 0.5982 [0.5816, 0.6148] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.1,point=sample) | blind_trust | 0.9578 [0.9544, 0.9612] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.1,point=sample) | fujii_yoshida | 0.9571 [0.9536, 0.9606] | 3000 | 0.004 |
| stochastic_from_dists(n=50,err=0.1,point=sample) | fujii_yoshida_refined | 0.9578 [0.9544, 0.9612] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.1,point=sample) | karisani_rosp | 0.9555 [0.9518, 0.9592] | 3000 | 0.006 |
| stochastic_from_dists(n=50,err=0.1,point=sample) | karisani_cosp | 0.9528 [0.9488, 0.9567] | 3000 | 0.014 |
| stochastic_from_dists(n=50,err=0.25,point=sample) | prophet_median_max | 0.5448 [0.5247, 0.5650] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.25,point=sample) | dynkin | 0.5768 [0.5604, 0.5932] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.25,point=sample) | blind_trust | 0.5969 [0.5915, 0.6022] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.25,point=sample) | fujii_yoshida | 0.6127 [0.5979, 0.6275] | 3000 | 0.865 |
| stochastic_from_dists(n=50,err=0.25,point=sample) | fujii_yoshida_refined | 0.5814 [0.5705, 0.5922] | 3000 | 0.298 |
| stochastic_from_dists(n=50,err=0.25,point=sample) | karisani_rosp | 0.6001 [0.5851, 0.6152] | 3000 | 0.876 |
| stochastic_from_dists(n=50,err=0.25,point=sample) | karisani_cosp | 0.5705 [0.5542, 0.5867] | 3000 | 0.993 |
| stochastic_from_dists(n=50,err=0.5,point=sample) | prophet_median_max | 0.5846 [0.5626, 0.6066] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.5,point=sample) | dynkin | 0.5466 [0.5297, 0.5636] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.5,point=sample) | blind_trust | 0.5985 [0.5873, 0.6096] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.5,point=sample) | fujii_yoshida | 0.5978 [0.5815, 0.6141] | 3000 | 0.974 |
| stochastic_from_dists(n=50,err=0.5,point=sample) | fujii_yoshida_refined | 0.5700 [0.5531, 0.5869] | 3000 | 0.614 |
| stochastic_from_dists(n=50,err=0.5,point=sample) | karisani_rosp | 0.5657 [0.5499, 0.5814] | 3000 | 0.976 |
| stochastic_from_dists(n=50,err=0.5,point=sample) | karisani_cosp | 0.5395 [0.5242, 0.5548] | 3000 | 1.000 |
| stochastic_from_dists(n=50,err=0.75,point=sample) | prophet_median_max | 0.5899 [0.5654, 0.6145] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.75,point=sample) | dynkin | 0.4947 [0.4765, 0.5129] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.75,point=sample) | blind_trust | 0.4196 [0.4072, 0.4321] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=0.75,point=sample) | fujii_yoshida | 0.5258 [0.5078, 0.5438] | 3000 | 0.994 |
| stochastic_from_dists(n=50,err=0.75,point=sample) | fujii_yoshida_refined | 0.4483 [0.4290, 0.4676] | 3000 | 0.891 |
| stochastic_from_dists(n=50,err=0.75,point=sample) | karisani_rosp | 0.5025 [0.4850, 0.5201] | 3000 | 0.994 |
| stochastic_from_dists(n=50,err=0.75,point=sample) | karisani_cosp | 0.4894 [0.4724, 0.5065] | 3000 | 1.000 |
| stochastic_from_dists(n=50,err=1.0,point=sample) | prophet_median_max | 0.6244 [0.5976, 0.6512] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.0,point=sample) | dynkin | 0.4743 [0.4537, 0.4949] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.0,point=sample) | blind_trust | 0.0665 [0.0634, 0.0697] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.0,point=sample) | fujii_yoshida | 0.4923 [0.4730, 0.5116] | 3000 | 1.000 |
| stochastic_from_dists(n=50,err=1.0,point=sample) | fujii_yoshida_refined | 0.3532 [0.3336, 0.3728] | 3000 | 0.998 |
| stochastic_from_dists(n=50,err=1.0,point=sample) | karisani_rosp | 0.4850 [0.4652, 0.5048] | 3000 | 1.000 |
| stochastic_from_dists(n=50,err=1.0,point=sample) | karisani_cosp | 0.4720 [0.4515, 0.4925] | 3000 | 1.000 |
| stochastic_from_dists(n=50,err=1.5,point=sample) | prophet_median_max | 0.6891 [0.6472, 0.7310] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.5,point=sample) | dynkin | 0.4824 [0.4407, 0.5241] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.5,point=sample) | blind_trust | 0.1301 [0.1157, 0.1445] | 3000 | 0.000 |
| stochastic_from_dists(n=50,err=1.5,point=sample) | fujii_yoshida | 0.4929 [0.4516, 0.5343] | 3000 | 1.000 |
| stochastic_from_dists(n=50,err=1.5,point=sample) | fujii_yoshida_refined | 0.3929 [0.3478, 0.4380] | 3000 | 0.995 |
| stochastic_from_dists(n=50,err=1.5,point=sample) | karisani_rosp | 0.4868 [0.4460, 0.5276] | 3000 | 1.000 |
| stochastic_from_dists(n=50,err=1.5,point=sample) | karisani_cosp | 0.4622 [0.4297, 0.4947] | 3000 | 1.000 |

Distribution sources:
- synthetic: candidate i ~ LogNormal(mu_i, sigma=0.1), mu_i ~ Unif(0.0,2.0), prediction = mean of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=0.25), mu_i ~ Unif(0.0,2.0), prediction = mean of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=0.5), mu_i ~ Unif(0.0,2.0), prediction = mean of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=0.75), mu_i ~ Unif(0.0,2.0), prediction = mean of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=1.0), mu_i ~ Unif(0.0,2.0), prediction = mean of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=1.5), mu_i ~ Unif(0.0,2.0), prediction = mean of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=0.1), mu_i ~ Unif(0.0,2.0), prediction = median of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=0.25), mu_i ~ Unif(0.0,2.0), prediction = median of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=0.5), mu_i ~ Unif(0.0,2.0), prediction = median of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=0.75), mu_i ~ Unif(0.0,2.0), prediction = median of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=1.0), mu_i ~ Unif(0.0,2.0), prediction = median of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=1.5), mu_i ~ Unif(0.0,2.0), prediction = median of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=0.1), mu_i ~ Unif(0.0,2.0), prediction = sample of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=0.25), mu_i ~ Unif(0.0,2.0), prediction = sample of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=0.5), mu_i ~ Unif(0.0,2.0), prediction = sample of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=0.75), mu_i ~ Unif(0.0,2.0), prediction = sample of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=1.0), mu_i ~ Unif(0.0,2.0), prediction = sample of the same distribution
- synthetic: candidate i ~ LogNormal(mu_i, sigma=1.5), mu_i ~ Unif(0.0,2.0), prediction = sample of the same distribution
