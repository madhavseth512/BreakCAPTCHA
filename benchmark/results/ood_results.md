# Cross-Generator Evaluation

Each row is a different renderer. The `Seen in training?` column is authoritative and comes from `data/processed/dataset_info.json`: rows marked `trained` report IN-DISTRIBUTION accuracy. Only rows marked `HELD OUT` measure generalization to a renderer the model has never seen -- do not read the trained rows as evidence of transfer.

> **This model was trained for 6 of 40 epochs** before the run was interrupted; the numbers below are a lower bound, not a converged result.

| Generator | Seen in training? | n | Exact | Per-char | CER | Len-err |
|---|:--:|---:|---:|---:|---:|---:|
| `captcha_baseline` | trained | 300 | **79.00%** | 95.07% | 0.067 | 5.3% |
| `captcha_fonts` | trained | 300 | **79.67%** | 95.42% | 0.069 | 5.3% |
| `securimage_style` | trained | 300 | **86.33%** | 97.38% | 0.037 | 4.7% |
| `claptcha` | trained | 300 | **74.00%** | 92.69% | 0.078 | 2.0% |
| `svg_captcha` | **HELD OUT** | 300 | **0.00%** | 22.02% | 0.907 | 58.0% |

Only `svg_captcha` measures generalization: the other rows are renderers the model was trained on, so they report in-distribution accuracy.


**Domain gap:** control 79.00% exact vs 0.00%–86.33% on held-out renderers — a drop of -7.3 to 79.0 points.


## Sample predictions

- **`captcha_baseline`**: 040T->040T  0BQY->0BQY  0MPX->0MPX  0NUD->0NU0 X  0QCE->0QCE  0SVQ->0SVQ  0X4H->0X4H  10JR->10JR
- **`captcha_fonts`**: 04BH->O4BH X  07YY->07YY  08OK->08OK  0HIO->0HIP X  0R1A->0EM X  0UAW->0UAW  0UG4->0UG4  10E6->I0E6 X
- **`securimage_style`**: 038D->038D  04CO->04CO  0A53->0A53  0EAT->OEAT X  0JPT->0JPT  0O2Q->OO2Q X  12OI->12OI  12P7->I12P7 X
- **`claptcha`**: 0ALM->OALM X  0FB9->0EB9 X  0JP4->0JP4  0LDA->OLDA X  0YZS->0YLS X  11N7->11N7  13Q9->J3Q9 X  1496->1496
- **`svg_captcha`**: 01H5->MCS X  0HE0->MMCM X  0N6J->MMUCV X  0YNV->MHJCV X  140S->WM0S X  1AX2->WMH9 X  1DUN->WUNJC X  1OKA->WOMLM X
