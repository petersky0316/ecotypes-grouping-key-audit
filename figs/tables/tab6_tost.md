<!-- Tab6 TOST equivalence for randomized group partitions, +/-2 pts; design-specific -->

| table | model | contrast | n_parts | margin_pts | holdout_groups_plant | holdout_groups_other | holdout_rows_plant | holdout_rows_other | mean_plant | mean_other | diff_pts | sd_plant_pts | sd_other_pts | se_pts | df | ci90_lo_pts | ci90_hi_pts | p_lower | p_upper | tost_p | equivalent | degenerate_zero_variance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | LR | rep_within_minus_plant | 20 | 2 | 114 | 114 | 7292 | 7295 | 0.0742 | 0.0719 | -0.237 | 0.731 | 0.963 | 0.27 | 35.4 | -0.693 | 0.22 | 7.536e-08 | 4.303e-10 | 7.536e-08 | yes | no |
| raw | LR | rep_pooled_minus_plant | 20 | 2 | 114 | 107 | 7292 | 7102 | 0.0742 | 0.077 | 0.281 | 0.731 | 1.072 | 0.29 | 33.5 | -0.21 | 0.772 | 2.05e-09 | 5.673e-07 | 5.673e-07 | yes | no |
| raw | RF | rep_within_minus_plant | 20 | 2 | 114 | 114 | 7292 | 7295 | 0.0704 | 0.0739 | 0.345 | 0.929 | 1.054 | 0.314 | 37.4 | -0.185 | 0.874 | 3.219e-09 | 2.968e-06 | 2.968e-06 | yes | no |
| raw | RF | rep_pooled_minus_plant | 20 | 2 | 114 | 107 | 7292 | 7102 | 0.0704 | 0.0731 | 0.266 | 0.929 | 1.073 | 0.317 | 37.2 | -0.269 | 0.801 | 8.837e-09 | 1.635e-06 | 1.635e-06 | yes | no |
| cropped | LR | rep_within_minus_plant | 20 | 2 | 87 | 99 | 4443 | 4704 | 0.0895 | 0.0916 | 0.208 | 0.961 | 1.173 | 0.339 | 36.6 | -0.365 | 0.78 | 6.745e-08 | 2.991e-06 | 2.991e-06 | yes | no |
| cropped | LR | rep_pooled_minus_plant | 20 | 2 | 87 | 92 | 4443 | 4834 | 0.0895 | 0.0939 | 0.447 | 0.961 | 1.015 | 0.313 | 37.9 | -0.08 | 0.974 | 9.808e-10 | 7.346e-06 | 7.346e-06 | yes | no |
| cropped | RF | rep_within_minus_plant | 20 | 2 | 87 | 99 | 4443 | 4704 | 0.1098 | 0.1523 | 4.249 | 0.974 | 1.224 | 0.35 | 36.2 | 3.658 | 4.84 | 7.909e-20 | 1 | 1 | no | no |
| cropped | RF | rep_pooled_minus_plant | 20 | 2 | 87 | 92 | 4443 | 4834 | 0.1098 | 0.1531 | 4.332 | 0.974 | 1.135 | 0.334 | 37.1 | 3.768 | 4.897 | 5.678e-21 | 1 | 1 | no | no |
