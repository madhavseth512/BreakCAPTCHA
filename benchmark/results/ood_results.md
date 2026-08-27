# Cross-Generator Evaluation

Each row is a different renderer. The `Seen in training?` column is authoritative and comes from `data/processed/dataset_info.json`: rows marked `trained` report IN-DISTRIBUTION accuracy. Only rows marked `HELD OUT` measure generalization to a renderer the model has never seen -- do not read the trained rows as evidence of transfer.

| Generator | Seen in training? | n | Exact | Per-char | CER | Len-err |
|---|:--:|---:|---:|---:|---:|---:|
| `captcha_baseline` | trained | 300 | **88.00%** | 97.27% | 0.033 | 2.3% |
| `captcha_fonts` | **HELD OUT** | 300 | **75.33%** | 93.37% | 0.087 | 5.7% |
| `securimage_style` | trained | 300 | **98.33%** | 99.75% | 0.004 | 0.7% |
| `claptcha` | **HELD OUT** | 300 | **62.67%** | 89.74% | 0.117 | 5.0% |
| `domain_random` | trained | 300 | **66.00%** | 90.34% | 0.118 | 3.3% |
| `svg_captcha` | **HELD OUT** | 300 | **6.67%** | 53.61% | 0.526 | 17.0% |

Only `captcha_fonts`, `claptcha`, `svg_captcha` measures generalization: the other rows are renderers the model was trained on, so they report in-distribution accuracy.


**Domain gap:** control 88.00% exact vs 6.67%–98.33% on held-out renderers — a drop of -10.3 to 81.3 points.


## Sample predictions

- **`captcha_baseline`**: 040T->040T  0BQY->0BQY  0MPX->0MPX  0NUD->0NU0 X  0QCE->0QCE  0SVQ->0SVQ  0X4H->0X4H  10JR->1OJR X
- **`captcha_fonts`**: 04BH->O4BH X  07YY->O1YY X  08OK->08OK  0HIO->0H1P X  0R1A->CH1A X  0UAW->OUAW X  0UG4->0UG4  10E6->I0E6 X
- **`securimage_style`**: 038D->038D  04CO->04CO  0A53->0A53  0EAT->0EAT  0JPT->0JPT  0O2Q->0O2Q  12OI->12OI  12P7->12P7
- **`claptcha`**: 0ALM->OALM X  0FB9->0FB9  0JP4->0JP4  0LDA->0LDA  0YZS->0YLS X  11N7->I1N7 X  13Q9->13Q9  1496->1496
- **`domain_random`**: 02C1->02C1  04XD->04XD  08XX->08XX  0F2Q->CF2Q X  0LB8->9LB8 X  0LZR->0LZR  0VOD->0VDD X  0X73->0X73
- **`svg_captcha`**: 01H5->91Y5 X  0HE0->9H59 X  0N6J->9JC61 X  0YNV->DTJCJ X  140S->1495 X  1AX2->17X2 X  1DUN->YDYJC X  1OKA->4OYA X
