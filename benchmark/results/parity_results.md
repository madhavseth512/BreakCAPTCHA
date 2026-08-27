# Preprocessing Parity: Python vs Extension Canvas

Python resizes with `cv2.INTER_AREA` (true area average); the extension
draws into a 200x32 canvas, which Chrome downscales with a bilinear-style
filter. The reported accuracy is measured on the Python path, so this
checks whether it also describes what the extension actually runs.

Sample: 200 images from `captcha_baseline`.

| Measure | Value |
|---|---:|
| mean pixel diff | 0.00447 (1.14/255) |
| p99 pixel diff | 0.05838 (14.89/255) |
| max pixel diff | 0.29731 (75.81/255) |
| mean correlation | 0.996573 |
| **identical decodes** | **96.00%** |
| accuracy, Python path | 86.00% |
| accuracy, canvas path | 86.00% |
| accuracy delta | +0.00 points |
