# Stage 2 experiments

`*` marks a hit. `(g)` means the best crop also contains the object.

## ViT-B-32-quickgelu:openai

| setup | all | Q01-Q05 | new | grounded | Q01 | Q02 | Q03 | Q04 | Q05 | Q06 | Q07 | Q08 | Q09 | Q10 | Q11 | Q12 | Q13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| whole frame | 7/13 | 3/5 | 4/8 | - | V3@10 | *V2@19.5 | *V2@35 | *V1@3.5 | V4@0 | V3@10 | *V2@51 | *V3@9.5 | *V4@0 | *V3@10 | V1@43.5 | V3@54.5 | V4@45 |
| medium crops, weight 0.5 | 9/13 | 4/5 | 5/8 | 2/4 | *V1@27.5 | *V2@19.5 | *V2@35 | *V1@21.5 | V2@19.5 | *V1@18.5 | *V2@54.5 | *V3@9.5(g) | *V4@6.5(g) | *V3@10 | V1@2.5 | V3@40 | V4@57 |
| medium+small, weight 0.5 | 8/13 | 4/5 | 4/8 | 3/4 | *V1@27.5 | *V2@19.5 | *V2@38 | *V1@13.5 | V4@54.5 | *V1@27.5(g) | *V2@34 | *V3@18.5(g) | *V4@1(g) | V3@56.5 | V1@2.5 | V3@40 | V4@0 |
| medium+small, crops only | 8/13 | 4/5 | 4/8 | 3/4 | *V1@20 | *V2@16 | *V2@37.5 | *V1@13.5 | V2@33 | *V1@40.5(g) | *V2@39.5 | *V3@12.5(g) | *V4@59(g) | V3@41 | V4@38.5 | V3@40 | V4@25 |

Rank of the first correct frame:

| setup | Q01 | Q02 | Q03 | Q04 | Q05 | Q06 | Q07 | Q08 | Q09 | Q10 | Q11 | Q12 | Q13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| whole frame | 4 | 1 | 1 | 1 | 184 | 12 | 1 | 1 | 1 | 1 | 144 | 7 | 46 |
| medium crops, weight 0.5 | 1 | 1 | 1 | 1 | 53 | 1 | 1 | 1 | 1 | 1 | 156 | 15 | 52 |
| medium+small, weight 0.5 | 1 | 1 | 1 | 1 | 17 | 1 | 1 | 1 | 1 | 8 | 91 | 34 | 43 |
| medium+small, crops only | 1 | 1 | 1 | 1 | 4 | 1 | 1 | 1 | 1 | 39 | 14 | 41 | 52 |

## ViT-B-16:datacomp_xl_s13b_b90k

| setup | all | Q01-Q05 | new | grounded | Q01 | Q02 | Q03 | Q04 | Q05 | Q06 | Q07 | Q08 | Q09 | Q10 | Q11 | Q12 | Q13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| whole frame | 8/13 | 4/5 | 4/8 | - | *V1@58.5 | *V2@19.5 | *V2@32.5 | *V1@22.5 | V2@20.5 | *V1@57.5 | *V2@48 | *V3@7 | V1@15 | *V3@6 | V1@10.5 | V3@53 | V1@59.5 |
| medium crops, weight 0.5 | 9/13 | 4/5 | 5/8 | 3/4 | *V1@53 | *V2@18.5 | *V2@32.5 | *V1@25.5 | V2@19.5 | *V1@15 | *V2@27(g) | *V3@7(g) | *V4@5.5(g) | *V3@0 | V1@10.5 | V3@53.5 | V1@11 |
| medium+small, weight 0.5 | 9/13 | 4/5 | 5/8 | 3/4 | *V1@53 | *V2@18.5 | *V2@32.5 | *V1@5 | V2@33.5 | *V1@57.5(g) | *V2@24.5 | *V3@16(g) | *V4@5.5(g) | *V3@0 | V1@10.5 | V3@53 | V1@9.5 |
| medium+small, crops only | 8/13 | 4/5 | 4/8 | 2/4 | *V1@46.5 | *V2@18.5 | *V2@34.5 | *V1@5 | V2@33.5 | *V1@10 | *V2@23.5 | *V3@12.5(g) | *V4@13(g) | V3@38 | V4@15 | V3@54 | V4@7.5 |

Rank of the first correct frame:

| setup | Q01 | Q02 | Q03 | Q04 | Q05 | Q06 | Q07 | Q08 | Q09 | Q10 | Q11 | Q12 | Q13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| whole frame | 1 | 1 | 1 | 1 | 21 | 1 | 1 | 1 | 3 | 1 | 291 | 6 | 156 |
| medium crops, weight 0.5 | 1 | 1 | 1 | 1 | 20 | 1 | 1 | 1 | 1 | 1 | 215 | 5 | 180 |
| medium+small, weight 0.5 | 1 | 1 | 1 | 1 | 7 | 1 | 1 | 1 | 1 | 1 | 133 | 6 | 90 |
| medium+small, crops only | 1 | 1 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 8 | 4 | 12 | 21 |

## ViT-B-16-SigLIP2:webli

| setup | all | Q01-Q05 | new | grounded | Q01 | Q02 | Q03 | Q04 | Q05 | Q06 | Q07 | Q08 | Q09 | Q10 | Q11 | Q12 | Q13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| whole frame | 9/13 | 4/5 | 5/8 | - | *V1@43.5 | *V2@19 | *V2@34 | *V1@46 | V2@34.5 | *V1@2.5 | *V2@49 | *V3@46.5 | *V4@55.5 | *V3@0 | V1@3 | V3@0 | V4@0 |
| medium crops, weight 0.5 | 9/13 | 4/5 | 5/8 | 2/4 | *V1@53.5 | *V2@19 | *V2@34 | *V1@50 | V2@19.5 | *V1@44.5 | *V2@24 | *V3@19.5(g) | *V4@55(g) | *V3@0 | V1@3 | V3@53 | V4@22 |
| medium+small, weight 0.5 | 11/13 | 5/5 | 6/8 | 3/4 | *V1@53.5 | *V2@19 | *V2@34 | *V1@43.5 | *V2@48.5 | *V1@29(g) | *V2@23 | *V3@19.5(g) | *V4@55(g) | *V3@0 | V1@12.5 | V3@53 | *V4@9.5 |
| medium+small, crops only | 10/13 | 5/5 | 5/8 | 3/4 | *V1@53.5 | *V2@23 | *V2@38 | *V1@0.5 | *V2@48.5 | *V1@28(g) | *V2@23 | *V3@12.5(g) | *V4@50(g) | *V3@4.5 | V4@3.5 | V3@53 | V4@1.5 |

Rank of the first correct frame:

| setup | Q01 | Q02 | Q03 | Q04 | Q05 | Q06 | Q07 | Q08 | Q09 | Q10 | Q11 | Q12 | Q13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| whole frame | 1 | 1 | 1 | 1 | 7 | 1 | 1 | 1 | 1 | 1 | 10 | 9 | 2 |
| medium crops, weight 0.5 | 1 | 1 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 47 | 5 | 2 |
| medium+small, weight 0.5 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 8 | 5 | 1 |
| medium+small, crops only | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 5 | 3 |

## Cost of indexing whole frame + medium + small crops

| model | crops encoded | of | encode s | total s | vectors MB |
|---|---|---|---|---|---|
| ViT-B-32-quickgelu:openai | 7418 | 11880 | 37.747 | 66.353 | 7.6 |
| ViT-B-16:datacomp_xl_s13b_b90k | 7418 | 11880 | 140.562 | 169.812 | 7.6 |
| ViT-B-16-SigLIP2:webli | 7418 | 11880 | 168.788 | 199.647 | 11.39 |

## Skipping unchanged crops (first model)

| | crops encoded | total s | hits |
|---|---|---|---|
| skip unchanged | 7418 | 66.353 | 8/13 |
| encode all | 11880 | 98.819 | 7/13 |

Same top frame for 10 of 13 queries.
