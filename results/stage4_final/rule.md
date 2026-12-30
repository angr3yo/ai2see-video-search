# Stage 4 decision rule

## Cut-off, from the 24 calibration queries only

| view | weakest present | strongest absent | cut-off |
|---|---|---|---|
| 640 px, 2 crops | 0.9149 | 0.8019 | 0.8584 |
| 1280 px, 2 crops | 0.9241 | 0.7443 | 0.8342 |

## Held-out videos

The cut-off is chosen without one video's queries and tested on them.

| held out | cut-off | calibration decisions right |
|---|---|---|
| V1 | 0.8584 | 7 of 7 |
| V2 | 0.8584 | 5 of 5 |
| V3 | 0.8709 | 6 of 6 |
| V4 | 0.7832 | 5 of 6 |

## The whole rule on the recorded checks

| cut-off | calibration (24) | before/after calibration (10) | public queries (24) | wrong public answers |
|---|---|---|---|---|
| 0.8000 | 23 | 6 | 21 | Q12, Q19, Q22 |
| 0.8200 | 24 | 7 | 21 | Q12, Q19, Q22 |
| 0.8400 | 24 | 8 | 21 | Q12, Q19, Q22 |
| 0.8584 (used) | 24 | 8 | 21 | Q12, Q19, Q22 |
| 0.8800 | 24 | 8 | 20 | Q12, Q19, Q22, Q23 |
| 0.9000 | 24 | 8 | 21 | Q12, Q19, Q23 |
| 0.9200 | 23 | 8 | 20 | Q12, Q19, Q22, Q23 |

## Every answer at the cut-off used

| query | answer | P(yes) | checks | right? |
|---|---|---|---|---|
| C01 | V1 59.5 s | 0.973 | 1 | yes |
| C02 | V2 26.0 s | 0.9241 | 1 | yes |
| C03 | V1 29.0 s | 0.9898 | 1 | yes |
| C04 | V3 42.5 s | 0.8594 | 1 | yes |
| C05 | V4 12.0 s | 0.9725 | 1 | yes |
| C06 | V1 47.0 s | 0.9755 | 1 | yes |
| C07 | V2 26.0 s | 0.9632 | 1 | yes |
| C08 | V1 49.5 s | 0.9765 | 1 | yes |
| C09 | V4 53.5 s | 0.982 | 1 | yes |
| C10 | V3 47.5 s | 0.9794 | 1 | yes |
| C11 | V4 52.5 s | 0.9455 | 1 | yes |
| C12 | V1 23.0 s | 0.9669 | 1 | yes |
| C13 | NOT_FOUND | - | 3 | yes |
| C14 | NOT_FOUND | - | 3 | yes |
| C15 | NOT_FOUND | - | 3 | yes |
| C16 | NOT_FOUND | - | 3 | yes |
| C17 | NOT_FOUND | - | 3 | yes |
| C18 | NOT_FOUND | - | 3 | yes |
| C19 | NOT_FOUND | - | 3 | yes |
| C20 | NOT_FOUND | - | 12 | yes |
| C21 | NOT_FOUND | - | 12 | yes |
| C22 | NOT_FOUND | - | 3 | yes |
| C23 | NOT_FOUND | - | 3 | yes |
| C24 | NOT_FOUND | - | 3 | yes |
| T01 | V2 34.0 s | 0.9859 | 2 | yes |
| T02 | V2 17.0 s | 0.9586 | 2 | yes |
| T03 | V4 51.0 s | 0.9488 | 7 | yes |
| T04 | V4 9.5 s | 0.9789 | 9 | **no** |
| T05 | V4 29.0 s | 0.9548 | 8 | yes |
| T06 | V3 26.0 s | 0.9592 | 13 | yes |
| T07 | V3 1.0 s | 0.9814 | 7 | yes |
| T08 | NOT_FOUND | - | 17 | yes |
| T09 | NOT_FOUND | - | 19 | yes |
| T10 | V4 51.0 s | 0.914 | 7 | **no** |
| Q01 | V1 3.0 s | 0.9369 | 1 | yes |
| Q02 | V2 17.0 s | 0.9879 | 1 | yes |
| Q03 | V2 33.5 s | 0.9841 | 1 | yes |
| Q04 | V1 43.5 s | 0.9716 | 1 | yes |
| Q05 | V2 51.0 s | 0.9636 | 3 | yes |
| Q06 | V1 28.0 s | 0.9416 | 1 | yes |
| Q07 | V2 13.5 s | 0.9241 | 2 | yes |
| Q08 | V3 19.5 s | 0.9669 | 1 | yes |
| Q09 | V4 55.0 s | 0.995 | 1 | yes |
| Q10 | V3 0.0 s | 0.9669 | 1 | yes |
| Q11 | V4 29.0 s | 0.9608 | 2 | yes |
| Q12 | V3 52.0 s | 0.8767 | 3 | **no** |
| Q13 | V4 9.5 s | 0.9717 | 1 | yes |
| Q14 | NOT_FOUND | - | 3 | yes |
| Q15 | V1 47.0 s | 0.9797 | 1 | yes |
| Q16 | NOT_FOUND | - | 3 | yes |
| Q17 | V1 41.5 s | 0.9649 | 1 | yes |
| Q18 | NOT_FOUND | - | 3 | yes |
| Q19 | V4 22.0 s | 0.8808 | 2 | **no** |
| Q20 | NOT_FOUND | - | 3 | yes |
| Q21 | V2 50.0 s | 0.9135 | 1 | yes |
| Q22 | V2 17.0 s | 0.8954 | 2 | **no** |
| Q23 | V4 52.5 s | 0.8763 | 2 | yes |
| Q24 | V3 56.0 s | 0.9579 | 6 | yes |

Checks that were needed but not recorded: 8.
