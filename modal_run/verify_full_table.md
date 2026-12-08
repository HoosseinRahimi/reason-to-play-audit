# Full metric-by-metric comparison (280 values)

Local = committed `space/results/` (run on the 2-CPU sandbox); Modal = `modal_run/outputs/results/`. All values from `results/{rebuilt,released}/{discovery_emd,bootstrap_emd,bootstrap_diff,solve_rates}.csv`.

| metric | local (`results/`) | Modal | abs. diff | match? |
|---|---|---|---|---|
| discovery EMD [rebuilt] DDQN / EMD_PC_nowarm | 3.389505881 | 3.389505881 | 0.0e+00 | yes |
| discovery EMD [rebuilt] DDQN / EMD_PC_warm | 3.389505881 | 3.389505881 | 0.0e+00 | yes |
| discovery EMD [rebuilt] EfficientZero / EMD_PC_nowarm | 2.386423195 | 2.386423195 | 4.4e-16 | yes |
| discovery EMD [rebuilt] EfficientZero / EMD_PC_warm | 3.244940286 | 3.244940286 | 4.4e-16 | yes |
| discovery EMD [rebuilt] EMPA / EMD_PC_nowarm | 0.5081967832 | 0.5081967832 | 1.1e-16 | yes |
| discovery EMD [rebuilt] EMPA / EMD_PC_warm | 0.5081967832 | 0.5081967832 | 1.1e-16 | yes |
| discovery EMD [rebuilt] DeepSeek-V3.2 / EMD_PC_nowarm | 0.3706087615 | 0.3706087615 | 5.6e-17 | yes |
| discovery EMD [rebuilt] DeepSeek-V3.2 / EMD_PC_warm | 0.3706087615 | 0.3706087615 | 5.6e-17 | yes |
| discovery EMD [rebuilt] DeepSeek V4-Pro / EMD_PC_nowarm | 0.3023270531 | 0.3023270531 | 0.0e+00 | yes |
| discovery EMD [rebuilt] DeepSeek V4-Pro / EMD_PC_warm | 0.3023270531 | 0.3023270531 | 0.0e+00 | yes |
| discovery EMD [rebuilt] DeepSeek V4-Flash / EMD_PC_nowarm | 0.3306389741 | 0.3306389741 | 0.0e+00 | yes |
| discovery EMD [rebuilt] DeepSeek V4-Flash / EMD_PC_warm | 0.3306389741 | 0.3306389741 | 0.0e+00 | yes |
| discovery EMD [rebuilt] Qwen3.5-9B / EMD_PC_nowarm | 0.307795098 | 0.307795098 | 5.6e-17 | yes |
| discovery EMD [rebuilt] Qwen3.5-9B / EMD_PC_warm | 0.307795098 | 0.307795098 | 5.6e-17 | yes |
| discovery EMD [rebuilt] Qwen3.5-27B / EMD_PC_nowarm | 0.4132473864 | 0.4132473864 | 1.1e-16 | yes |
| discovery EMD [rebuilt] Qwen3.5-27B / EMD_PC_warm | 0.4132473864 | 0.4132473864 | 1.1e-16 | yes |
| discovery EMD [rebuilt] Qwen3.5-35B / EMD_PC_nowarm | 0.3981806157 | 0.3981806157 | 5.6e-17 | yes |
| discovery EMD [rebuilt] Qwen3.5-35B / EMD_PC_warm | 0.3981806157 | 0.3981806157 | 5.6e-17 | yes |
| discovery EMD [rebuilt] Qwen3.5-122B / EMD_PC_nowarm | 0.340499018 | 0.340499018 | 5.6e-17 | yes |
| discovery EMD [rebuilt] Qwen3.5-122B / EMD_PC_warm | 0.340499018 | 0.340499018 | 5.6e-17 | yes |
| discovery EMD [rebuilt] Qwen3.5-397B / EMD_PC_nowarm | 0.3780558914 | 0.3780558914 | 5.6e-17 | yes |
| discovery EMD [rebuilt] Qwen3.5-397B / EMD_PC_warm | 0.3780558914 | 0.3780558914 | 5.6e-17 | yes |
| bootstrap EMD 95% CI [rebuilt] DDQN / ci_lo | 3.012610835 | 3.012610835 | 8.9e-16 | yes |
| bootstrap EMD 95% CI [rebuilt] DDQN / ci_hi | 3.818465048 | 3.818465048 | 4.4e-16 | yes |
| bootstrap EMD 95% CI [rebuilt] EfficientZero / ci_lo | 2.327879882 | 2.327879882 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [rebuilt] EfficientZero / ci_hi | 4.649307348 | 4.649307348 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [rebuilt] EMPA / ci_lo | 0.3071345222 | 0.3071345222 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [rebuilt] EMPA / ci_hi | 0.8390436189 | 0.8390436189 | 1.1e-16 | yes |
| bootstrap EMD 95% CI [rebuilt] DeepSeek-V3.2 / ci_lo | 0.1679064054 | 0.1679064054 | 2.8e-17 | yes |
| bootstrap EMD 95% CI [rebuilt] DeepSeek-V3.2 / ci_hi | 0.7674762256 | 0.7674762256 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [rebuilt] DeepSeek V4-Pro / ci_lo | 0.1262951665 | 0.1262951665 | 2.8e-17 | yes |
| bootstrap EMD 95% CI [rebuilt] DeepSeek V4-Pro / ci_hi | 0.6255253305 | 0.6255253305 | 1.1e-16 | yes |
| bootstrap EMD 95% CI [rebuilt] DeepSeek V4-Flash / ci_lo | 0.1424090045 | 0.1424090045 | 2.8e-17 | yes |
| bootstrap EMD 95% CI [rebuilt] DeepSeek V4-Flash / ci_hi | 0.7652262794 | 0.7652262794 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [rebuilt] Qwen3.5-9B / ci_lo | 0.1911351652 | 0.1911351652 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [rebuilt] Qwen3.5-9B / ci_hi | 0.7088429225 | 0.7088429225 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [rebuilt] Qwen3.5-27B / ci_lo | 0.1848373993 | 0.1848373993 | 2.8e-17 | yes |
| bootstrap EMD 95% CI [rebuilt] Qwen3.5-27B / ci_hi | 0.8125997837 | 0.8125997837 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [rebuilt] Qwen3.5-35B / ci_lo | 0.1947987682 | 0.1947987682 | 2.8e-17 | yes |
| bootstrap EMD 95% CI [rebuilt] Qwen3.5-35B / ci_hi | 0.7522205536 | 0.7522205536 | 1.1e-16 | yes |
| bootstrap EMD 95% CI [rebuilt] Qwen3.5-122B / ci_lo | 0.1410589012 | 0.1410589012 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [rebuilt] Qwen3.5-122B / ci_hi | 0.7778533161 | 0.7778533161 | 1.1e-16 | yes |
| bootstrap EMD 95% CI [rebuilt] Qwen3.5-397B / ci_lo | 0.1591851989 | 0.1591851989 | 2.8e-17 | yes |
| bootstrap EMD 95% CI [rebuilt] Qwen3.5-397B / ci_hi | 0.7432667995 | 0.7432667995 | 2.2e-16 | yes |
| solve rate [rebuilt] Human / solve_rate_available | 0.7540509259 | 0.7540509259 | 0.0e+00 | yes |
| solve rate [rebuilt] Human / solve_rate_reached | 0.7606538237 | 0.7606538237 | 0.0e+00 | yes |
| solve rate [rebuilt] DDQN / solve_rate_available | 0.3712121212 | 0.3712121212 | 0.0e+00 | yes |
| solve rate [rebuilt] DDQN / solve_rate_reached | 0.6228813559 | 0.6228813559 | 0.0e+00 | yes |
| solve rate [rebuilt] EfficientZero / solve_rate_available | 0.5050505051 | 0.5050505051 | 0.0e+00 | yes |
| solve rate [rebuilt] EfficientZero / solve_rate_reached | 0.7462686567 | 0.7462686567 | 0.0e+00 | yes |
| solve rate [rebuilt] EMPA / solve_rate_available | 0.6419753086 | 0.6419753086 | 0.0e+00 | yes |
| solve rate [rebuilt] EMPA / solve_rate_reached | 0.6419753086 | 0.6419753086 | 0.0e+00 | yes |
| solve rate [rebuilt] DeepSeek-V3.2 / solve_rate_available | 0.6481481481 | 0.6481481481 | 0.0e+00 | yes |
| solve rate [rebuilt] DeepSeek-V3.2 / solve_rate_reached | 0.9210526316 | 0.9210526316 | 0.0e+00 | yes |
| solve rate [rebuilt] DeepSeek V4-Pro / solve_rate_available | 0.4074074074 | 0.4074074074 | 0.0e+00 | yes |
| solve rate [rebuilt] DeepSeek V4-Pro / solve_rate_reached | 0.8979591837 | 0.8979591837 | 0.0e+00 | yes |
| solve rate [rebuilt] DeepSeek V4-Flash / solve_rate_available | 0.5925925926 | 0.5925925926 | 0.0e+00 | yes |
| solve rate [rebuilt] DeepSeek V4-Flash / solve_rate_reached | 0.8767123288 | 0.8767123288 | 0.0e+00 | yes |
| solve rate [rebuilt] Qwen3.5-9B / solve_rate_available | 0.1111111111 | 0.1111111111 | 0.0e+00 | yes |
| solve rate [rebuilt] Qwen3.5-9B / solve_rate_reached | 0.6 | 0.6 | 0.0e+00 | yes |
| solve rate [rebuilt] Qwen3.5-27B / solve_rate_available | 0.4722222222 | 0.4722222222 | 0.0e+00 | yes |
| solve rate [rebuilt] Qwen3.5-27B / solve_rate_reached | 0.8360655738 | 0.8360655738 | 0.0e+00 | yes |
| solve rate [rebuilt] Qwen3.5-35B / solve_rate_available | 0.3518518519 | 0.3518518519 | 0.0e+00 | yes |
| solve rate [rebuilt] Qwen3.5-35B / solve_rate_reached | 0.7916666667 | 0.7916666667 | 0.0e+00 | yes |
| solve rate [rebuilt] Qwen3.5-122B / solve_rate_available | 0.3518518519 | 0.3518518519 | 0.0e+00 | yes |
| solve rate [rebuilt] Qwen3.5-122B / solve_rate_reached | 0.7916666667 | 0.7916666667 | 0.0e+00 | yes |
| solve rate [rebuilt] Qwen3.5-397B / solve_rate_available | 0.5462962963 | 0.5462962963 | 0.0e+00 | yes |
| solve rate [rebuilt] Qwen3.5-397B / solve_rate_reached | 0.8805970149 | 0.8805970149 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek-V3.2 - DDQN / diff_point | -3.01889712 | -3.01889712 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek-V3.2 - DDQN / ci_lo | -3.301407168 | -3.301407168 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek-V3.2 - DDQN / ci_hi | -2.636066127 | -2.636066127 | 4.4e-16 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Pro - DDQN / diff_point | -3.087178828 | -3.087178828 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Pro - DDQN / ci_lo | -3.36962623 | -3.36962623 | 4.4e-16 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Pro - DDQN / ci_hi | -2.73078139 | -2.73078139 | 4.4e-16 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Flash - DDQN / diff_point | -3.058866907 | -3.058866907 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Flash - DDQN / ci_lo | -3.330215259 | -3.330215259 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Flash - DDQN / ci_hi | -2.662640973 | -2.662640973 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-9B - DDQN / diff_point | -3.081710783 | -3.081710783 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-9B - DDQN / ci_lo | -3.299154468 | -3.299154468 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-9B - DDQN / ci_hi | -2.669770633 | -2.669770633 | 4.4e-16 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-27B - DDQN / diff_point | -2.976258495 | -2.976258495 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-27B - DDQN / ci_lo | -3.263049403 | -3.263049403 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-27B - DDQN / ci_hi | -2.655020979 | -2.655020979 | 4.4e-16 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-35B - DDQN / diff_point | -2.991325266 | -2.991325266 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-35B - DDQN / ci_lo | -3.269343083 | -3.269343083 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-35B - DDQN / ci_hi | -2.667621556 | -2.667621556 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-122B - DDQN / diff_point | -3.049006863 | -3.049006863 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-122B - DDQN / ci_lo | -3.348622522 | -3.348622522 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-122B - DDQN / ci_hi | -2.621590299 | -2.621590299 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-397B - DDQN / diff_point | -3.01144999 | -3.01144999 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-397B - DDQN / ci_lo | -3.298335882 | -3.298335882 | 4.4e-16 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-397B - DDQN / ci_hi | -2.69825349 | -2.69825349 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek-V3.2 - EfficientZero / diff_point | -2.874331525 | -2.874331525 | 4.4e-16 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek-V3.2 - EfficientZero / ci_lo | -4.174671137 | -4.174671137 | 8.9e-16 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek-V3.2 - EfficientZero / ci_hi | -1.913020502 | -1.913020502 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Pro - EfficientZero / diff_point | -2.942613233 | -2.942613233 | 4.4e-16 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Pro - EfficientZero / ci_lo | -4.233119359 | -4.233119359 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Pro - EfficientZero / ci_hi | -2.004508214 | -2.004508214 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Flash - EfficientZero / diff_point | -2.914301312 | -2.914301312 | 4.4e-16 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Flash - EfficientZero / ci_lo | -4.217495067 | -4.217495067 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Flash - EfficientZero / ci_hi | -1.934469978 | -1.934469978 | 4.4e-16 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-9B - EfficientZero / diff_point | -2.937145188 | -2.937145188 | 4.4e-16 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-9B - EfficientZero / ci_lo | -4.200834933 | -4.200834933 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-9B - EfficientZero / ci_hi | -1.940794573 | -1.940794573 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-27B - EfficientZero / diff_point | -2.8316929 | -2.8316929 | 4.4e-16 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-27B - EfficientZero / ci_lo | -4.186371454 | -4.186371454 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-27B - EfficientZero / ci_hi | -1.906021088 | -1.906021088 | 2.2e-16 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-35B - EfficientZero / diff_point | -2.84675967 | -2.84675967 | 4.4e-16 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-35B - EfficientZero / ci_lo | -4.165097419 | -4.165097419 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-35B - EfficientZero / ci_hi | -1.896531626 | -1.896531626 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-122B - EfficientZero / diff_point | -2.904441268 | -2.904441268 | 4.4e-16 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-122B - EfficientZero / ci_lo | -4.250028168 | -4.250028168 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-122B - EfficientZero / ci_hi | -1.899604008 | -1.899604008 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-397B - EfficientZero / diff_point | -2.866884395 | -2.866884395 | 4.4e-16 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-397B - EfficientZero / ci_lo | -4.190246955 | -4.190246955 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-397B - EfficientZero / ci_hi | -1.937340105 | -1.937340105 | 4.4e-16 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek-V3.2 - EMPA / diff_point | -0.1375880217 | -0.1375880217 | 5.6e-17 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek-V3.2 - EMPA / ci_lo | -0.2527954174 | -0.2527954174 | 5.6e-17 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek-V3.2 - EMPA / ci_hi | 0.1212590184 | 0.1212590184 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Pro - EMPA / diff_point | -0.2058697301 | -0.2058697301 | 1.1e-16 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Pro - EMPA / ci_lo | -0.3185073509 | -0.3185073509 | 1.7e-16 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Pro - EMPA / ci_hi | -0.02418019547 | -0.02418019547 | 5.6e-17 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Flash - EMPA / diff_point | -0.1775578091 | -0.1775578091 | 1.1e-16 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Flash - EMPA / ci_lo | -0.2838037267 | -0.2838037267 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] DeepSeek V4-Flash - EMPA / ci_hi | 0.09090031538 | 0.09090031538 | 5.6e-17 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-9B - EMPA / diff_point | -0.2004016852 | -0.2004016852 | 5.6e-17 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-9B - EMPA / ci_lo | -0.2544851175 | -0.2544851175 | 5.6e-17 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-9B - EMPA / ci_hi | 0.0712102763 | 0.0712102763 | 5.6e-17 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-27B - EMPA / diff_point | -0.09494939683 | -0.09494939683 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-27B - EMPA / ci_lo | -0.221874241 | -0.221874241 | 0.0e+00 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-27B - EMPA / ci_hi | 0.07348426246 | 0.07348426246 | 2.1e-16 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-35B - EMPA / diff_point | -0.1100161675 | -0.1100161675 | 5.6e-17 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-35B - EMPA / ci_lo | -0.2210179225 | -0.2210179225 | 5.6e-17 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-35B - EMPA / ci_hi | 0.06139045852 | 0.06139045852 | 6.9e-18 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-122B - EMPA / diff_point | -0.1676977652 | -0.1676977652 | 1.7e-16 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-122B - EMPA / ci_lo | -0.3193535324 | -0.3193535324 | 5.6e-17 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-122B - EMPA / ci_hi | 0.1512375903 | 0.1512375903 | 2.8e-17 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-397B - EMPA / diff_point | -0.1301408918 | -0.1301408918 | 5.6e-17 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-397B - EMPA / ci_lo | -0.2477721214 | -0.2477721214 | 1.7e-16 | yes |
| bootstrap diff vs reference [rebuilt] Qwen3.5-397B - EMPA / ci_hi | 0.0385583782 | 0.0385583782 | 5.6e-17 | yes |
| discovery EMD [released] DDQN / EMD_PC_nowarm | 3.06544643 | 3.06544643 | 0.0e+00 | yes |
| discovery EMD [released] DDQN / EMD_PC_warm | 3.06544643 | 3.06544643 | 0.0e+00 | yes |
| discovery EMD [released] EfficientZero / EMD_PC_nowarm | 2.364758794 | 2.364758794 | 0.0e+00 | yes |
| discovery EMD [released] EfficientZero / EMD_PC_warm | 3.223275886 | 3.223275886 | 0.0e+00 | yes |
| discovery EMD [released] EMPA / EMD_PC_nowarm | 0.4865323828 | 0.4865323828 | 5.6e-17 | yes |
| discovery EMD [released] EMPA / EMD_PC_warm | 0.4865323828 | 0.4865323828 | 5.6e-17 | yes |
| discovery EMD [released] DeepSeek-V3.2 / EMD_PC_nowarm | 0.3489443611 | 0.3489443611 | 5.6e-17 | yes |
| discovery EMD [released] DeepSeek-V3.2 / EMD_PC_warm | 0.3489443611 | 0.3489443611 | 5.6e-17 | yes |
| discovery EMD [released] DeepSeek V4-Pro / EMD_PC_nowarm | 0.2806626527 | 0.2806626527 | 0.0e+00 | yes |
| discovery EMD [released] DeepSeek V4-Pro / EMD_PC_warm | 0.2806626527 | 0.2806626527 | 0.0e+00 | yes |
| discovery EMD [released] DeepSeek V4-Flash / EMD_PC_nowarm | 0.6466653138 | 0.6466653138 | 1.1e-16 | yes |
| discovery EMD [released] DeepSeek V4-Flash / EMD_PC_warm | 0.6466653138 | 0.6466653138 | 1.1e-16 | yes |
| discovery EMD [released] Qwen3.5-9B / EMD_PC_nowarm | 0.2861306977 | 0.2861306977 | 0.0e+00 | yes |
| discovery EMD [released] Qwen3.5-9B / EMD_PC_warm | 0.2861306977 | 0.2861306977 | 0.0e+00 | yes |
| discovery EMD [released] Qwen3.5-27B / EMD_PC_nowarm | 0.391582986 | 0.391582986 | 5.6e-17 | yes |
| discovery EMD [released] Qwen3.5-27B / EMD_PC_warm | 0.391582986 | 0.391582986 | 5.6e-17 | yes |
| discovery EMD [released] Qwen3.5-35B / EMD_PC_nowarm | 0.3765162154 | 0.3765162154 | 5.6e-17 | yes |
| discovery EMD [released] Qwen3.5-35B / EMD_PC_warm | 0.3765162154 | 0.3765162154 | 5.6e-17 | yes |
| discovery EMD [released] Qwen3.5-122B / EMD_PC_nowarm | 0.3188346177 | 0.3188346177 | 0.0e+00 | yes |
| discovery EMD [released] Qwen3.5-122B / EMD_PC_warm | 0.3188346177 | 0.3188346177 | 0.0e+00 | yes |
| discovery EMD [released] Qwen3.5-397B / EMD_PC_nowarm | 0.356391491 | 0.356391491 | 0.0e+00 | yes |
| discovery EMD [released] Qwen3.5-397B / EMD_PC_warm | 0.356391491 | 0.356391491 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] DDQN / ci_lo | 2.705528491 | 2.705528491 | 4.4e-16 | yes |
| bootstrap EMD 95% CI [released] DDQN / ci_hi | 3.467797323 | 3.467797323 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] EfficientZero / ci_lo | 2.320077612 | 2.320077612 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] EfficientZero / ci_hi | 4.630129295 | 4.630129295 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] EMPA / ci_lo | 0.3059318695 | 0.3059318695 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] EMPA / ci_hi | 0.7767997529 | 0.7767997529 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] DeepSeek-V3.2 / ci_lo | 0.1659772321 | 0.1659772321 | 2.8e-17 | yes |
| bootstrap EMD 95% CI [released] DeepSeek-V3.2 / ci_hi | 0.7282045998 | 0.7282045998 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] DeepSeek V4-Pro / ci_lo | 0.1252635645 | 0.1252635645 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] DeepSeek V4-Pro / ci_hi | 0.5686392715 | 0.5686392715 | 1.1e-16 | yes |
| bootstrap EMD 95% CI [released] DeepSeek V4-Flash / ci_lo | 0.3501988908 | 0.3501988908 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] DeepSeek V4-Flash / ci_hi | 1.051187874 | 1.051187874 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] Qwen3.5-9B / ci_lo | 0.1894255563 | 0.1894255563 | 5.6e-17 | yes |
| bootstrap EMD 95% CI [released] Qwen3.5-9B / ci_hi | 0.6579256339 | 0.6579256339 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] Qwen3.5-27B / ci_lo | 0.1833226552 | 0.1833226552 | 2.8e-17 | yes |
| bootstrap EMD 95% CI [released] Qwen3.5-27B / ci_hi | 0.7399046412 | 0.7399046412 | 1.1e-16 | yes |
| bootstrap EMD 95% CI [released] Qwen3.5-35B / ci_lo | 0.1935566348 | 0.1935566348 | 2.8e-17 | yes |
| bootstrap EMD 95% CI [released] Qwen3.5-35B / ci_hi | 0.6956268681 | 0.6956268681 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] Qwen3.5-122B / ci_lo | 0.1397787976 | 0.1397787976 | 2.8e-17 | yes |
| bootstrap EMD 95% CI [released] Qwen3.5-122B / ci_hi | 0.7277310064 | 0.7277310064 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] Qwen3.5-397B / ci_lo | 0.1565688491 | 0.1565688491 | 0.0e+00 | yes |
| bootstrap EMD 95% CI [released] Qwen3.5-397B / ci_hi | 0.6865694842 | 0.6865694842 | 1.1e-16 | yes |
| solve rate [released] Human / solve_rate_available | 0.7540509259 | 0.7540509259 | 0.0e+00 | yes |
| solve rate [released] Human / solve_rate_reached | 0.7606538237 | 0.7606538237 | 0.0e+00 | yes |
| solve rate [released] DDQN / solve_rate_available | 0.2840909091 | 0.2840909091 | 0.0e+00 | yes |
| solve rate [released] DDQN / solve_rate_reached | 0.4766949153 | 0.4766949153 | 0.0e+00 | yes |
| solve rate [released] EfficientZero / solve_rate_available | 0.5050505051 | 0.5050505051 | 0.0e+00 | yes |
| solve rate [released] EfficientZero / solve_rate_reached | 0.7462686567 | 0.7462686567 | 0.0e+00 | yes |
| solve rate [released] EMPA / solve_rate_available | 0.6419753086 | 0.6419753086 | 0.0e+00 | yes |
| solve rate [released] EMPA / solve_rate_reached | 0.6419753086 | 0.6419753086 | 0.0e+00 | yes |
| solve rate [released] DeepSeek-V3.2 / solve_rate_available | 0.6481481481 | 0.6481481481 | 0.0e+00 | yes |
| solve rate [released] DeepSeek-V3.2 / solve_rate_reached | 0.9210526316 | 0.9210526316 | 0.0e+00 | yes |
| solve rate [released] DeepSeek V4-Pro / solve_rate_available | 0.4074074074 | 0.4074074074 | 0.0e+00 | yes |
| solve rate [released] DeepSeek V4-Pro / solve_rate_reached | 0.8979591837 | 0.8979591837 | 0.0e+00 | yes |
| solve rate [released] DeepSeek V4-Flash / solve_rate_available | 0.5982905983 | 0.5982905983 | 0.0e+00 | yes |
| solve rate [released] DeepSeek V4-Flash / solve_rate_reached | 0.875 | 0.875 | 0.0e+00 | yes |
| solve rate [released] Qwen3.5-9B / solve_rate_available | 0.1111111111 | 0.1111111111 | 0.0e+00 | yes |
| solve rate [released] Qwen3.5-9B / solve_rate_reached | 0.5714285714 | 0.5714285714 | 0.0e+00 | yes |
| solve rate [released] Qwen3.5-27B / solve_rate_available | 0.4722222222 | 0.4722222222 | 0.0e+00 | yes |
| solve rate [released] Qwen3.5-27B / solve_rate_reached | 0.8360655738 | 0.8360655738 | 0.0e+00 | yes |
| solve rate [released] Qwen3.5-35B / solve_rate_available | 0.3518518519 | 0.3518518519 | 0.0e+00 | yes |
| solve rate [released] Qwen3.5-35B / solve_rate_reached | 0.7916666667 | 0.7916666667 | 0.0e+00 | yes |
| solve rate [released] Qwen3.5-122B / solve_rate_available | 0.3518518519 | 0.3518518519 | 0.0e+00 | yes |
| solve rate [released] Qwen3.5-122B / solve_rate_reached | 0.7916666667 | 0.7916666667 | 0.0e+00 | yes |
| solve rate [released] Qwen3.5-397B / solve_rate_available | 0.5462962963 | 0.5462962963 | 0.0e+00 | yes |
| solve rate [released] Qwen3.5-397B / solve_rate_reached | 0.8805970149 | 0.8805970149 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] DeepSeek-V3.2 - DDQN / diff_point | -2.716502069 | -2.716502069 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] DeepSeek-V3.2 - DDQN / ci_lo | -3.027943637 | -3.027943637 | 4.4e-16 | yes |
| bootstrap diff vs reference [released] DeepSeek-V3.2 - DDQN / ci_hi | -2.313877041 | -2.313877041 | 4.4e-16 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Pro - DDQN / diff_point | -2.784783777 | -2.784783777 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Pro - DDQN / ci_lo | -3.090280711 | -3.090280711 | 4.4e-16 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Pro - DDQN / ci_hi | -2.437319047 | -2.437319047 | 4.4e-16 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Flash - DDQN / diff_point | -2.418781116 | -2.418781116 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Flash - DDQN / ci_lo | -2.783644358 | -2.783644358 | 8.9e-16 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Flash - DDQN / ci_hi | -2.006118357 | -2.006118357 | 4.4e-16 | yes |
| bootstrap diff vs reference [released] Qwen3.5-9B - DDQN / diff_point | -2.779315732 | -2.779315732 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-9B - DDQN / ci_lo | -3.042803347 | -3.042803347 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-9B - DDQN / ci_hi | -2.364966581 | -2.364966581 | 4.4e-16 | yes |
| bootstrap diff vs reference [released] Qwen3.5-27B - DDQN / diff_point | -2.673863444 | -2.673863444 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-27B - DDQN / ci_lo | -2.98923214 | -2.98923214 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-27B - DDQN / ci_hi | -2.329420459 | -2.329420459 | 4.4e-16 | yes |
| bootstrap diff vs reference [released] Qwen3.5-35B - DDQN / diff_point | -2.688930214 | -2.688930214 | 4.4e-16 | yes |
| bootstrap diff vs reference [released] Qwen3.5-35B - DDQN / ci_lo | -2.987516807 | -2.987516807 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-35B - DDQN / ci_hi | -2.343551509 | -2.343551509 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-122B - DDQN / diff_point | -2.746611812 | -2.746611812 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-122B - DDQN / ci_lo | -3.05720952 | -3.05720952 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-122B - DDQN / ci_hi | -2.30422394 | -2.30422394 | 4.4e-16 | yes |
| bootstrap diff vs reference [released] Qwen3.5-397B - DDQN / diff_point | -2.709054939 | -2.709054939 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-397B - DDQN / ci_lo | -3.031036727 | -3.031036727 | 4.4e-16 | yes |
| bootstrap diff vs reference [released] Qwen3.5-397B - DDQN / ci_hi | -2.370493038 | -2.370493038 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] DeepSeek-V3.2 - EfficientZero / diff_point | -2.874331525 | -2.874331525 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] DeepSeek-V3.2 - EfficientZero / ci_lo | -4.174671137 | -4.174671137 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] DeepSeek-V3.2 - EfficientZero / ci_hi | -1.913020502 | -1.913020502 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Pro - EfficientZero / diff_point | -2.942613233 | -2.942613233 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Pro - EfficientZero / ci_lo | -4.233119359 | -4.233119359 | 1.8e-15 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Pro - EfficientZero / ci_hi | -2.004508214 | -2.004508214 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Flash - EfficientZero / diff_point | -2.576610572 | -2.576610572 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Flash - EfficientZero / ci_lo | -3.944323402 | -3.944323402 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Flash - EfficientZero / ci_hi | -1.618432221 | -1.618432221 | 4.4e-16 | yes |
| bootstrap diff vs reference [released] Qwen3.5-9B - EfficientZero / diff_point | -2.937145188 | -2.937145188 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-9B - EfficientZero / ci_lo | -4.200834933 | -4.200834933 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-9B - EfficientZero / ci_hi | -1.940794573 | -1.940794573 | 4.4e-16 | yes |
| bootstrap diff vs reference [released] Qwen3.5-27B - EfficientZero / diff_point | -2.8316929 | -2.8316929 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-27B - EfficientZero / ci_lo | -4.186371454 | -4.186371454 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-27B - EfficientZero / ci_hi | -1.906021088 | -1.906021088 | 4.4e-16 | yes |
| bootstrap diff vs reference [released] Qwen3.5-35B - EfficientZero / diff_point | -2.84675967 | -2.84675967 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-35B - EfficientZero / ci_lo | -4.165097419 | -4.165097419 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-35B - EfficientZero / ci_hi | -1.896531626 | -1.896531626 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-122B - EfficientZero / diff_point | -2.904441268 | -2.904441268 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-122B - EfficientZero / ci_lo | -4.250028168 | -4.250028168 | 1.8e-15 | yes |
| bootstrap diff vs reference [released] Qwen3.5-122B - EfficientZero / ci_hi | -1.899604008 | -1.899604008 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-397B - EfficientZero / diff_point | -2.866884395 | -2.866884395 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-397B - EfficientZero / ci_lo | -4.190246955 | -4.190246955 | 8.9e-16 | yes |
| bootstrap diff vs reference [released] Qwen3.5-397B - EfficientZero / ci_hi | -1.937340105 | -1.937340105 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] DeepSeek-V3.2 - EMPA / diff_point | -0.1375880217 | -0.1375880217 | 1.1e-16 | yes |
| bootstrap diff vs reference [released] DeepSeek-V3.2 - EMPA / ci_lo | -0.2527954174 | -0.2527954174 | 5.6e-17 | yes |
| bootstrap diff vs reference [released] DeepSeek-V3.2 - EMPA / ci_hi | 0.1212590184 | 0.1212590184 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Pro - EMPA / diff_point | -0.2058697301 | -0.2058697301 | 5.6e-17 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Pro - EMPA / ci_lo | -0.3185073509 | -0.3185073509 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Pro - EMPA / ci_hi | -0.02418019547 | -0.02418019547 | 1.1e-16 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Flash - EMPA / diff_point | 0.1601329309 | 0.1601329309 | 1.7e-16 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Flash - EMPA / ci_lo | -0.05566746623 | -0.05566746623 | 5.6e-17 | yes |
| bootstrap diff vs reference [released] DeepSeek V4-Flash - EMPA / ci_hi | 0.4322416132 | 0.4322416132 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-9B - EMPA / diff_point | -0.2004016852 | -0.2004016852 | 5.6e-17 | yes |
| bootstrap diff vs reference [released] Qwen3.5-9B - EMPA / ci_lo | -0.2544851175 | -0.2544851175 | 5.6e-17 | yes |
| bootstrap diff vs reference [released] Qwen3.5-9B - EMPA / ci_hi | 0.0712102763 | 0.0712102763 | 5.6e-17 | yes |
| bootstrap diff vs reference [released] Qwen3.5-27B - EMPA / diff_point | -0.09494939683 | -0.09494939683 | 1.1e-16 | yes |
| bootstrap diff vs reference [released] Qwen3.5-27B - EMPA / ci_lo | -0.221874241 | -0.221874241 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-27B - EMPA / ci_hi | 0.07348426246 | 0.07348426246 | 5.6e-17 | yes |
| bootstrap diff vs reference [released] Qwen3.5-35B - EMPA / diff_point | -0.1100161675 | -0.1100161675 | 1.1e-16 | yes |
| bootstrap diff vs reference [released] Qwen3.5-35B - EMPA / ci_lo | -0.2210179225 | -0.2210179225 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-35B - EMPA / ci_hi | 0.06139045852 | 0.06139045852 | 0.0e+00 | yes |
| bootstrap diff vs reference [released] Qwen3.5-122B - EMPA / diff_point | -0.1676977652 | -0.1676977652 | 5.6e-17 | yes |
| bootstrap diff vs reference [released] Qwen3.5-122B - EMPA / ci_lo | -0.3193535324 | -0.3193535324 | 5.6e-17 | yes |
| bootstrap diff vs reference [released] Qwen3.5-122B - EMPA / ci_hi | 0.1512375903 | 0.1512375903 | 5.6e-17 | yes |
| bootstrap diff vs reference [released] Qwen3.5-397B - EMPA / diff_point | -0.1301408918 | -0.1301408918 | 5.6e-17 | yes |
| bootstrap diff vs reference [released] Qwen3.5-397B - EMPA / ci_lo | -0.2477721214 | -0.2477721214 | 5.6e-17 | yes |
| bootstrap diff vs reference [released] Qwen3.5-397B - EMPA / ci_hi | 0.0385583782 | 0.0385583782 | 5.6e-17 | yes |
