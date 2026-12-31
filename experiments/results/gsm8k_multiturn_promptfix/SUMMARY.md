# GSM8K prompt-fix and COLD campaign results

Exact match is completed sessions whose closing answer equals the GSM8K gold value.

| Result directory | File | Mode | Exact | Parse failures | Completed | Evicted |
| --- | --- | --- | --- | --- | --- | --- |
| gsm8k_multiturn_promptfix | main_all_hot.json | all-hot | 71/200 | 13 | 200 | 157 |
| gsm8k_multiturn_promptfix | main_mixed_int8.json | mixed int8 | 73/200 | 12 | 200 | 151 |
| gsm8k_multiturn_promptfix | main_mixed_int4.json | mixed int4 | 62/200 | 11 | 200 | 126 |
| gsm8k_multiturn_promptfix | main_uniform_int8.json | uniform-int8 | 73/200 | 6 | 200 | 0 |
| gsm8k_multiturn_warm512_promptfix | main_mixed_int8.json | mixed int8 | 73/200 | 13 | 200 | 166 |
| gsm8k_multiturn_warm512_promptfix | main_mixed_int4.json | mixed int4 | 69/200 | 12 | 200 | 150 |
| gsm8k_multiturn_warm1536_promptfix | main_mixed_int8.json | mixed int8 | 73/200 | 12 | 200 | 101 |
| gsm8k_multiturn_warm1536_promptfix | main_mixed_int4.json | mixed int4 | 59/200 | 11 | 200 | 40 |
| gsm8k_multiturn_cold_enabled_pool1024_warm512_start070_stop055 | mixed_int8.json | mixed int8 | 72/200 | 12 | 200 | 92 |
| gsm8k_multiturn_cold_enabled_pool1024_warm512_start070_stop055 | mixed_int4.json | mixed int4 | 57/200 | 13 | 200 | 72 |
| gsm8k_multiturn_cold_enabled_pool1024_warm1024_start070_stop055 | mixed_int8.json | mixed int8 | 73/200 | 13 | 200 | 26 |
| gsm8k_multiturn_cold_enabled_pool1024_warm1024_start070_stop055 | mixed_int4.json | mixed int4 | 52/200 | 11 | 200 | 11 |
| gsm8k_multiturn_cold_enabled_pool1024_warm1536_start070_stop055 | mixed_int8.json | mixed int8 | 74/200 | 13 | 200 | 24 |
| gsm8k_multiturn_cold_enabled_pool1024_warm1536_start070_stop055 | mixed_int4.json | mixed int4 | 52/200 | 13 | 200 | 0 |
| gsm8k_multiturn_cold_enabled_pool1024_warm512_start070_stop055_Qwen_Qwen3-1.7B | mixed_int8.json | mixed int8 | 146/200 | 5 | 200 | 189 |
| gsm8k_multiturn_cold_enabled_pool1024_warm512_start070_stop055_Qwen_Qwen3-1.7B | mixed_int4.json | mixed int4 | 143/200 | 4 | 200 | 185 |
| gsm8k_multiturn_cold_enabled_pool1024_warm1024_start070_stop055_Qwen_Qwen3-1.7B | mixed_int8.json | mixed int8 | 148/200 | 5 | 200 | 167 |
| gsm8k_multiturn_cold_enabled_pool1024_warm1024_start070_stop055_Qwen_Qwen3-1.7B | mixed_int4.json | mixed int4 | 143/200 | 4 | 200 | 157 |
| gsm8k_multiturn_cold_enabled_pool1024_warm1536_start070_stop055_Qwen_Qwen3-1.7B | mixed_int8.json | mixed int8 | 153/200 | 4 | 200 | 113 |
| gsm8k_multiturn_cold_enabled_pool1024_warm1536_start070_stop055_Qwen_Qwen3-1.7B | mixed_int4.json | mixed int4 | 136/200 | 6 | 200 | 97 |
| gsm8k_multiturn_promptfix_branches | feature_cold-cpu-restore_mixed_int8.json | mixed int8 | 74/200 | 12 | 200 | 141 |
| gsm8k_multiturn_promptfix_branches | feature_cold-cpu-restore_all_hot.json | all-hot | 70/200 | 12 | 200 | 157 |
| gsm8k_multiturn_promptfix_branches | feature_cold-cpu-restore_mixed_int4.json | mixed int4 | 63/200 | 12 | 200 | 118 |
| gsm8k_multiturn_promptfix_branches | feature_shared-warm-prefix_mixed_int8.json | mixed int8 | 76/200 | 11 | 200 | 134 |
| gsm8k_multiturn_promptfix_branches | feature_shared-warm-prefix_all_hot.json | all-hot | 70/200 | 13 | 200 | 157 |
| gsm8k_multiturn_promptfix_branches | feature_shared-warm-prefix_mixed_int4.json | mixed int4 | 61/200 | 9 | 200 | 100 |
| gsm8k_multiturn_promptfix_branches | feature_overlap-demotion_mixed_int8.json | mixed int8 | 78/200 | 12 | 200 | 160 |
| gsm8k_multiturn_promptfix_branches | feature_overlap-demotion_all_hot.json | all-hot | 70/200 | 12 | 200 | 157 |
| gsm8k_multiturn_promptfix_branches | feature_overlap-demotion_mixed_int4.json | mixed int4 | 61/200 | 10 | 200 | 96 |
| gsm8k_multiturn_promptfix_branches | feature_recency-window_mixed_int8.json | mixed int8 | 75/200 | 12 | 200 | 142 |
| gsm8k_multiturn_promptfix_branches | feature_recency-window_all_hot.json | all-hot | 70/200 | 12 | 200 | 157 |
| gsm8k_multiturn_promptfix_branches | feature_recency-window_mixed_int4.json | mixed int4 | 59/200 | 11 | 200 | 112 |
| gsm8k_multiturn_Qwen_Qwen3-1.7B_promptfix_branches | feature_cold-cpu-restore_mixed_int8.json | mixed int8 | 146/200 | 6 | 200 | 187 |
| gsm8k_multiturn_Qwen_Qwen3-1.7B_promptfix_branches | feature_cold-cpu-restore_all_hot.json | all-hot | 143/200 | 6 | 200 | 194 |
| gsm8k_multiturn_Qwen_Qwen3-1.7B_promptfix_branches | feature_cold-cpu-restore_mixed_int4.json | mixed int4 | 140/200 | 5 | 200 | 181 |
| gsm8k_multiturn_Qwen_Qwen3-1.7B_promptfix_branches | feature_shared-warm-prefix_mixed_int8.json | mixed int8 | 149/200 | 4 | 200 | 185 |
| gsm8k_multiturn_Qwen_Qwen3-1.7B_promptfix_branches | feature_shared-warm-prefix_all_hot.json | all-hot | 146/200 | 5 | 200 | 196 |
| gsm8k_multiturn_Qwen_Qwen3-1.7B_promptfix_branches | feature_shared-warm-prefix_mixed_int4.json | mixed int4 | 143/200 | 6 | 200 | 179 |
| gsm8k_multiturn_Qwen_Qwen3-1.7B_promptfix_branches | feature_overlap-demotion_mixed_int8.json | mixed int8 | 147/200 | 5 | 200 | 182 |
| gsm8k_multiturn_Qwen_Qwen3-1.7B_promptfix_branches | feature_overlap-demotion_all_hot.json | all-hot | 145/200 | 6 | 200 | 194 |
| gsm8k_multiturn_Qwen_Qwen3-1.7B_promptfix_branches | feature_overlap-demotion_mixed_int4.json | mixed int4 | 138/200 | 5 | 200 | 174 |
| gsm8k_multiturn_Qwen_Qwen3-1.7B_promptfix_branches | feature_recency-window_mixed_int8.json | mixed int8 | 147/200 | 4 | 200 | 186 |
| gsm8k_multiturn_Qwen_Qwen3-1.7B_promptfix_branches | feature_recency-window_all_hot.json | all-hot | 146/200 | 5 | 200 | 194 |
| gsm8k_multiturn_Qwen_Qwen3-1.7B_promptfix_branches | feature_recency-window_mixed_int4.json | mixed int4 | 141/200 | 6 | 200 | 174 |
| Qwen_Qwen3-0.6B | all_hot_temp0p0.json | all-hot | 70/200 | 13 | 200 | 157 |
| Qwen_Qwen3-0.6B | all_hot_temp0p7.json | all-hot | 90/200 | 5 | 200 | 150 |
| Qwen_Qwen3-0.6B | mixed_int8_temp0p0.json | mixed int8 | 75/200 | 11 | 200 | 151 |
| Qwen_Qwen3-0.6B | mixed_int8_temp0p7.json | mixed int8 | 86/200 | 5 | 200 | 140 |
| Qwen_Qwen3-0.6B | mixed_int4_temp0p0.json | mixed int4 | 58/200 | 11 | 200 | 112 |
| Qwen_Qwen3-0.6B | mixed_int4_temp0p7.json | mixed int4 | 72/200 | 8 | 200 | 99 |
| Qwen_Qwen3-1.7B | all_hot_temp0p0.json | all-hot | 146/200 | 4 | 200 | 195 |
| Qwen_Qwen3-1.7B | all_hot_temp0p7.json | all-hot | 151/200 | 9 | 200 | 196 |
| Qwen_Qwen3-1.7B | mixed_int8_temp0p0.json | mixed int8 | 146/200 | 6 | 200 | 189 |
| Qwen_Qwen3-1.7B | mixed_int8_temp0p7.json | mixed int8 | 152/200 | 8 | 200 | 187 |
| Qwen_Qwen3-1.7B | mixed_int4_temp0p0.json | mixed int4 | 142/200 | 6 | 200 | 180 |
| Qwen_Qwen3-1.7B | mixed_int4_temp0p7.json | mixed int4 | 152/200 | 9 | 200 | 180 |
