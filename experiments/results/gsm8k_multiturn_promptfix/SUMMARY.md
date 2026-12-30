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
| gsm8k_multiturn_cold_enabled_pool1024_warm1024_start070_stop055 | mixed_int8.json | mixed int8 | 73/200 | 13 | 200 | 26 |
