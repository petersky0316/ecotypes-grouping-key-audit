<!-- Tab5a detector census; recall undefined (NaN) when GT is zero or absent -->

| table | split | detector | leaking_plants_gt | leaking_rows_gt | plants_flagged | rows_flagged | plant_recall_pct | false_flag_plants | needs_filename_schema | plants | fragmented_plants | fragmentation_pct | rows_on_fragmented_plants | n_rep_keys | merge_deficit_plants | images_per_key_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | NEW25split | D1_exact_feature_vector | 0 | 0 | 0 | 0 |  | 0 | no |  |  |  |  |  |  |  |
| raw | NEW25split | D2_dup_dataset_filename | 0 | 0 | 0 | 0 |  | 0 | yes |  |  |  |  |  |  |  |
| raw | NEW25split | D3_dup_filename_any_dataset | 0 | 0 | 0 | 0 |  | 0 | yes |  |  |  |  |  |  |  |
| raw | NEW25split | D4_dup_class_replicate_key | 0 | 0 | 0 | 0 |  | 0 | yes |  |  |  |  |  |  |  |
| raw | NEW8split | D1_exact_feature_vector | 0 | 0 | 0 | 0 |  | 0 | no |  |  |  |  |  |  |  |
| raw | NEW8split | D2_dup_dataset_filename | 0 | 0 | 0 | 0 |  | 0 | yes |  |  |  |  |  |  |  |
| raw | NEW8split | D3_dup_filename_any_dataset | 0 | 0 | 0 | 0 |  | 0 | yes |  |  |  |  |  |  |  |
| raw | NEW8split | D4_dup_class_replicate_key | 0 | 0 | 0 | 0 |  | 0 | yes |  |  |  |  |  |  |  |
| raw | split_free | D5_D6_identity_census |  |  |  |  |  |  |  | 575 | 1 | 0.17 | 62 | 530 | 45 | 66.08 |
| cropped | NEW25split | D1_exact_feature_vector | 0 | 0 | 0 | 0 |  | 0 | no |  |  |  |  |  |  |  |
| cropped | NEW25split | D2_dup_dataset_filename | 0 | 0 | 0 | 0 |  | 0 | yes |  |  |  |  |  |  |  |
| cropped | NEW25split | D3_dup_filename_any_dataset | 0 | 0 | 0 | 0 |  | 0 | yes |  |  |  |  |  |  |  |
| cropped | NEW25split | D4_dup_class_replicate_key | 0 | 0 | 0 | 0 |  | 0 | yes |  |  |  |  |  |  |  |
| cropped | NEW8split | D1_exact_feature_vector | 13 | 683 | 13 | 666 | 100 | 0 | no |  |  |  |  |  |  |  |
| cropped | NEW8split | D2_dup_dataset_filename | 13 | 683 | 0 | 0 | 0 | 0 | yes |  |  |  |  |  |  |  |
| cropped | NEW8split | D3_dup_filename_any_dataset | 13 | 683 | 13 | 666 | 100 | 0 | yes |  |  |  |  |  |  |  |
| cropped | NEW8split | D4_dup_class_replicate_key | 13 | 683 | 0 | 0 | 0 | 0 | yes |  |  |  |  |  |  |  |
| cropped | split_free | D5_D6_identity_census |  |  |  |  |  |  |  | 422 | 61 | 14.45 | 3289 | 445 | -23 | 50.66 |
