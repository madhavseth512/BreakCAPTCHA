# BreakCAPTCHA

**An on-device CAPTCHA recognition system: synthetic data → CRNN + CTC in TensorFlow → Chrome extension running TensorFlow.js, with a benchmark that measures whether it generalizes.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?logo=tensorflow&logoColor=white)
![TensorFlow.js](https://img.shields.io/badge/TensorFlow.js-4.10-FF6F00?logo=javascript&logoColor=white)
![Chrome](https://img.shields.io/badge/Chrome-Manifest%20V3-4285F4?logo=googlechrome&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

![BreakCAPTCHA solving a CAPTCHA on the local test page](assets/extension_demo.png)

<sub>Local test page. The screenshot shows an earlier version of the popup.</sub>

## Highlights

- **Reads whole CAPTCHAs** of 4–8 characters (A–Z, 0–9) without segmenting them.
- **Generalizes to renderers it never trained on:** **62.67%** exact-match on the `claptcha` package, which is never used in training, thanks to domain randomization.
- **Runs entirely in the browser.** No server, and no image leaves your machine for inference.
- **Finds the CAPTCHA and its input box** on the page, and passes 8/8 pages in the detection test set.
- **Measured, not assumed:** cross-renderer benchmark, detection tests, preprocessing parity and a TF.js load check.

## How it works

```mermaid
flowchart LR
    A[Synthetic CAPTCHAs<br/>randomized styles] --> B[Preprocess<br/>32×200 grayscale]
    B --> C[CRNN + CTC<br/>TensorFlow]
    C --> D[Export to<br/>TensorFlow.js]
    D --> E[Chrome extension<br/>detect → solve → fill]
    C --> F[Benchmark on<br/>unseen renderers]
```

Four convolution blocks extract features while keeping the image width as a 50-step sequence. Two bidirectional LSTMs read it left to right, and CTC decoding turns it into text of any supported length. See [model details](docs/training.md#model-details).

## Results

Trained on 48,000 synthetic CAPTCHAs, 60% of them domain-randomized across 313 fonts.

| In-distribution (12,000 validation images) | |
|---|---:|
| Exact-match accuracy | **75.89%** |
| Character error rate | **0.0514** |

Exact-match accuracy on renderers **held out of training** (300 images each):

| Renderer | Exact match |
|---|---:|
| `captcha_fonts` (new typefaces) | **75.33%** |
| `claptcha` (different package) | **62.67%** |
| `svg_captcha` (different language and rasteriser) | **6.67%** |

Training on a single renderer teaches a model that font rather than character shapes, so style is randomized instead. Full tables and analysis are in [Results and benchmarks](docs/results.md).

## Quick start

Requires Python 3.11 and Google Chrome.

```bash
git clone https://github.com/madhavseth512/BreakCAPTCHA.git
cd BreakCAPTCHA

py -3.11 -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

Model weights are not stored in the repository, so train one first:

```bash
python -m data.generate_captchas           # 1. generate data
python -m preprocessing.preprocess         # 2. preprocess
python -m model.train --overfit 100        # 3. quick wiring check
python -m model.train                      # 4. train (hours on CPU)
python -m model.evaluate                   # 5. evaluate

pip install tensorflowjs==4.10.0
python -m export.convert_to_tfjs           # 6. export
python -m export.build_extension           # 7. package the extension
```

Then open `chrome://extensions`, enable **Developer mode**, click **Load unpacked** and select `dist/extension/`. Options for each step are in the [training guide](docs/training.md); testing the extension is covered in the [extension guide](docs/extension.md).

## Project structure

```
data/            synthetic CAPTCHA generator
preprocessing/   resize and grayscale pipeline
model/           CRNN architecture, training, evaluation
export/          TF.js conversion and extension packaging
extension/       Chrome extension (Manifest V3)
benchmark/       generalization, detection, parity and load checks
test_page/       local demo page
docs/            detailed documentation
```

## Documentation

| Document | Contents |
|---|---|
| [Training guide](docs/training.md) | Every pipeline step, options and model architecture |
| [Extension guide](docs/extension.md) | Build, load, test, and design decisions |
| [Results and benchmarks](docs/results.md) | Accuracy, generalization, detection, parity |
| [Engineering notes](docs/engineering-notes.md) | Validation gates and the bugs behind them |
| [Benchmark suite](benchmark/README.md) | How each measurement works |

## Limitations

- **All data is synthetic.** Accuracy on CAPTCHAs from live sites has not been measured.
- **Thin, pale vector CAPTCHAs** (`svg_captcha`) still mostly fail.
- **Look-alike characters** such as `0`/`O` cause errors.
- **Detection is tested on 8 reconstructed pages**, not on the real web.
- **Not supported:** reCAPTCHA, hCaptcha, Turnstile, puzzle CAPTCHAs, cross-origin iframes and `blob:` image URLs.
- **No prebuilt release yet**, so using the extension requires training a model.

## Roadmap

- Publish a release with a prebuilt extension
- Randomize stroke width and rendering path to close the `svg_captcha` gap
- Show confidence scores and skip low-confidence fills
- Beam-search decoding and a smaller, quantized model
- Request per-site permissions instead of `<all_urls>`
- Run the validation gates in CI

## Responsible use

This is a learning and research project. CAPTCHAs exist to protect services from automated abuse. Use it only on your own pages, the included test page, or systems you have permission to test. The extension auto-fills on every site by default, so turn **Auto-solve** off or remove it when you are not testing.

## License

[MIT](LICENSE)
