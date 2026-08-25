# BASELINE (single-generator model, 4 characters)

Frozen copy of the cross-generator evaluation for the ORIGINAL model --
trained on captcha_baseline only, fixed 4-character labels. Kept so the
retrained multi-generator model has something to be compared against.

---

# Cross-Generator Evaluation

The model is trained on `captcha.ImageCaptcha` with its bundled font. Every row below except the control uses a renderer the model has never seen. `captcha_baseline` is the control: it should reproduce the in-distribution accuracy, and anything else means the harness is at fault rather than the model.

| Generator | n | Exact | Per-char | CER | Len-err | Description |
|---|---:|---:|---:|---:|---:|---|
| `captcha_baseline` | 300 | **95.67%** | 99.00% | 0.011 | 0.3% | captcha.ImageCaptcha, bundled font (identical to training data) |
| `captcha_fonts` | 300 | **28.67%** | 72.96% | 0.289 | 6.0% | captcha.ImageCaptcha with system fonts (font shift, same renderer) |
| `securimage_style` | 300 | **0.33%** | 22.55% | 0.794 | 18.3% | Securimage-style sine warp + strike-through line + per-char rotation |
| `claptcha` | 300 | **0.00%** | 16.13% | 0.852 | 32.3% | claptcha PyPI package (PIL renderer, arc/line noise, resample warp) |
| `svg_captcha` | 300 | **0.00%** | 0.00% | 0.969 | 96.0% | svg-captcha npm package (vector glyphs, rasterised by Chrome) |

**Domain gap:** control 95.67% exact vs 0.00%–28.67% on held-out renderers — a drop of 67.0 to 95.7 points.


## Sample predictions

- **`captcha_baseline`**: 040T->040T  0BQY->0BQY  0MPX->0MPX  0NUD->0NUD  0QCE->OQCE X  0SVQ->0SVQ  0X4H->0X4H  10JR->1OJR X
- **`captcha_fonts`**: 04BH->O4BH X  07YY->07YY  08OK->08OK  0HIO->0HTD X  0R1A->OH7A X  0UAW->OUVV X  0UG4->OUGA X  10E6->I0E6 X
- **`securimage_style`**: 038D->LJHU X  04CO->OACD X  0A53->PA5P X  0EAT->LCAI X  0JPT->QLP1 X  0O2Q->CL2P X  12OI->L2MI X  12P7->TIP7 X
- **`claptcha`**: 0ALM->CVVQ X  0FB9->OZ5 X  0JP4->7J71 X  0LDA->ZX7L X  0YZS->0TZT X  11N7->J1T17 X  13Q9->JFIP X  1496->L7PE X
- **`svg_captcha`**: 01H5->LL X  0HE0->L1 X  0N6J->LL X  0YNV->L1 X  140S->L1 X  1AX2->V1 X  1DUN->L1 X  1OKA->LL X
