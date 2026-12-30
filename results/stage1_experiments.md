# Stage 1 experiments

Default: first model, 2 fps, squash, command removed + templates. One factor changes per group.
Each cell is `video@time (margin)`. A positive margin is a hit.

## model

| setting | frames | hit@1 | Q01 | Q02 | Q03 | Q04 | Q05 |
|---|---|---|---|---|---|---|---|
| ViT-B-32-quickgelu:openai | 240 | 4/5 | V1@3.5 (+0.0974) | V2@19.5 (+0.0582) | V2@35.0 (+0.0219) | V1@3.5 (+0.0563) | V2@19.5 (-0.0220) |
| ViT-B-16-quickgelu:openai | 240 | 4/5 | V1@20.5 (+0.0910) | V2@18.5 (+0.0575) | V2@34.0 (+0.0336) | V1@37.0 (+0.0430) | V2@20.5 (-0.0132) |

## sampling

| setting | frames | hit@1 | Q01 | Q02 | Q03 | Q04 | Q05 |
|---|---|---|---|---|---|---|---|
| 0.2 fps | 24 | 4/5 | V1@50.0 (+0.0937) | V2@20.0 (+0.0611) | V2@35.0 (+0.0383) | V1@35.0 (+0.0482) | V2@35.0 (-0.0240) |
| 0.5 fps | 60 | 4/5 | V1@42.0 (+0.0957) | V2@20.0 (+0.0589) | V2@38.0 (+0.0201) | V1@14.0 (+0.0486) | V2@18.0 (-0.0141) |
| 1 fps | 120 | 4/5 | V1@1.0 (+0.0962) | V2@17.0 (+0.0573) | V2@35.0 (+0.0222) | V1@23.0 (+0.0505) | V2@17.0 (-0.0230) |
| 2 fps | 240 | 4/5 | V1@3.5 (+0.0974) | V2@19.5 (+0.0582) | V2@35.0 (+0.0219) | V1@3.5 (+0.0563) | V2@19.5 (-0.0220) |
| 4 fps | 480 | 4/5 | V1@3.5 (+0.0935) | V2@19.5 (+0.0582) | V2@35.27 (+0.0305) | V1@3.27 (+0.0568) | V2@20.77 (-0.0130) |

## fit

| setting | frames | hit@1 | Q01 | Q02 | Q03 | Q04 | Q05 |
|---|---|---|---|---|---|---|---|
| squash | 240 | 4/5 | V1@3.5 (+0.0974) | V2@19.5 (+0.0582) | V2@35.0 (+0.0219) | V1@3.5 (+0.0563) | V2@19.5 (-0.0220) |
| letterbox | 240 | 5/5 | V1@14.5 (+0.0335) | V2@17.5 (+0.0711) | V2@30.5 (+0.0055) | V1@19.5 (+0.0050) | V2@50.5 (+0.0085) |
| centercrop | 240 | 4/5 | V1@47.0 (+0.1040) | V2@19.0 (+0.0605) | V2@32.5 (+0.0261) | V1@14.5 (+0.0362) | V2@20.5 (-0.0191) |

## prompt

| setting | frames | hit@1 | Q01 | Q02 | Q03 | Q04 | Q05 |
|---|---|---|---|---|---|---|---|
| raw text | 240 | 4/5 | V1@3.5 (+0.0585) | V2@19.5 (+0.0557) | V2@35.0 (+0.0198) | V1@3.5 (+0.0359) | V2@19.5 (-0.0278) |
| command removed | 240 | 4/5 | V1@3.5 (+0.0799) | V2@19.5 (+0.0639) | V2@35.0 (+0.0169) | V1@3.5 (+0.0466) | V2@19.5 (-0.0306) |
| command removed + 4 templates | 240 | 4/5 | V1@3.5 (+0.0974) | V2@19.5 (+0.0582) | V2@35.0 (+0.0219) | V1@3.5 (+0.0563) | V2@19.5 (-0.0220) |

## Q05 wording test

| text | top frame | hit | rank of first correct frame |
|---|---|---|---|
| Show a pedestrian walking left across the foreground after the bus and bicycle are gone. | V2@19.5 | no | 64 |
| a pedestrian walking left across the foreground | V1@2.5 | no | 123 |
| a pedestrian walking across a parking lot | V2@34.5 | no | 3 |
| the bus and bicycle are gone | V2@19.5 | no | 17 |
| a bus and a bicycle | V2@19.5 | no | 20 |
