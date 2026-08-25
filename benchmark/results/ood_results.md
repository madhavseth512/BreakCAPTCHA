# Cross-Generator Evaluation

Each row is a different renderer. The `Seen in training?` column is authoritative and comes from `data/processed/dataset_info.json`: rows marked `trained` report IN-DISTRIBUTION accuracy. Only rows marked `HELD OUT` measure generalization to a renderer the model has never seen -- do not read the trained rows as evidence of transfer.

| Generator | Seen in training? | n | Exact | Per-char | CER | Len-err |
|---|:--:|---:|---:|---:|---:|---:|
| `captcha_baseline` | trained | 300 | **93.33%** | 98.40% | 0.020 | 1.3% |
| `captcha_fonts` | trained | 300 | **91.00%** | 98.05% | 0.028 | 1.7% |
| `securimage_style` | trained | 300 | **97.67%** | 99.50% | 0.007 | 0.7% |
| `claptcha` | trained | 300 | **90.67%** | 97.97% | 0.024 | 1.3% |
| `svg_captcha` | **HELD OUT** | 300 | **6.33%** | 58.77% | 0.611 | 43.0% |

Only `svg_captcha` measures generalization: the other rows are renderers the model was trained on, so they report in-distribution accuracy.


**Domain gap:** control 93.33% exact vs 6.33%–97.67% on held-out renderers — a drop of -4.3 to 87.0 points.


## Sample predictions

- **`captcha_baseline`**: 040T->040T  0BQY->0BQY  0MPX->0MPX  0NUD->0NUD  0QCE->OQCE X  0SVQ->0SVQ  0X4H->0X4H  10JR->10JR
- **`captcha_fonts`**: 04BH->O4BH X  07YY->07YY  08OK->08OK  0HIO->0HIO  0R1A->OR1A X  0UAW->0UAW  0UG4->0UG4  10E6->10E6
- **`securimage_style`**: 038D->038D  04CO->04CO  0A53->0A53  0EAT->OEAT X  0JPT->0JPT  0O2Q->0O2Q  12OI->12OI  12P7->12P7
- **`claptcha`**: 0ALM->OALM X  0FB9->0FB9  0JP4->0JP4  0LDA->0UD4A X  0YZS->0YZS  11N7->I1N7 X  13Q9->13Q9  1496->1496
- **`svg_captcha`**: 01H5->DYJC5 X  0HE0->MJCE9 X  0N6J->IDJCSI X  0YNV->DTJCV X  140S->7495 X  1AX2->IXX2 X  1DUN->7DJIJC X  1OKA->YOYL4 X
