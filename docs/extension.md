# Chrome extension

[← Back to README](../README.md)

## Build

Export a trained model first ([Phase 5](training.md#phase-5--export-to-tfjs)), then run either the manual steps or the build script below.

**Manual setup:**

```bash
# 1. Download the TF.js CPU-only bundles into extension/lib/
#    (The full tf.min.js bundle uses eval() for WebGL shaders,
#     which Chrome MV3 blocks — these three files avoid that.)
python - <<'EOF'
import urllib.request, os
base = 'extension/lib'
os.makedirs(base, exist_ok=True)
pkgs = [
    ('tf-core.min.js',        'tfjs-core'),
    ('tf-layers.min.js',      'tfjs-layers'),
    ('tf-backend-cpu.min.js', 'tfjs-backend-cpu'),
]
for fname, pkg in pkgs:
    url = f'https://cdn.jsdelivr.net/npm/@tensorflow/{pkg}@4.10.0/dist/{fname}'
    urllib.request.urlretrieve(url, os.path.join(base, fname))
    print(f'Downloaded {fname}')
EOF

# 2. Generate extension icons (uses cv2, already installed)
python extension/generate_icons.py

# 3. Generate local test CAPTCHAs
python test_page/generate_test_captchas.py
```

**Or just build the package:**

```bash
python -m export.build_extension
```

Verifies the converted model, downloads the three CPU-only TF.js bundles,
generates icons if needed, and writes `dist/extension/` plus `dist/extension.zip`.
It deliberately excludes any stale monolithic `tf.min.js` from `lib/` — that
bundle carries the WebGL backend, which MV3's CSP blocks, and shipping it
alongside the CPU bundles would only invite loading the wrong one.

`dist/extension.zip` is what should be attached to a GitHub release: the model
weights are gitignored, so without a release artifact a fresh clone cannot solve
anything until the whole pipeline has been re-run.

**Load the extension in Chrome:**

1. Open `chrome://extensions`
2. Enable **Developer mode** (top-right toggle)
3. Click **Load unpacked** and select `dist/extension/` if you used the build script, or `extension/` after the manual setup
4. The BreakCAPTCHA icon appears in the toolbar

**Test it:**

```bash
# Generate the test CAPTCHAs (the build script does not do this)
python test_page/generate_test_captchas.py

# Serve the local test page
python -m http.server 8080 --directory test_page
```

1. Open `http://localhost:8080` in Chrome
2. Reload the tab so the content scripts inject (first load after extension install)
3. With **Auto-solve** on (the default), the extension detects the CAPTCHA and fills
   the input on its own — click **Check** to verify. Clicking **Next** swaps the
   image and it re-solves automatically.
4. Or open the **BreakCAPTCHA** popup and click **Solve now** to solve on demand, or
   flip the toggle off to disable auto-solving.

> **Tip:** open the service-worker console (`chrome://extensions` → BreakCAPTCHA →
> *Inspect views: service worker*) to watch the `Model loaded` log and confirm
> `tf.memory()` `numTensors` stays flat across solves.

## How it works

The extension runs fully client-side with no CDN requests at runtime, and works hands-free: it detects CAPTCHAs, runs the model, and fills the answer without any click. An **Auto-solve** toggle (stored in `chrome.storage.local`) gates that behavior, and the popup's **Solve now** button covers the manual case.

**Where inference runs.** The model is hosted in the **background service worker**, not the content script or popup. Chrome MV3 isolates content scripts from the page's `window`, which prevents the TF.js UMD global from registering there; and hands-free operation means solving while no popup is open, so the popup can't host the model either. The worker is the one context that is both isolated from those problems and persistent.

**Why the CPU-only bundles.** Three separate TF.js packages are bundled locally (`tf-core`, `tf-layers`, `tf-backend-cpu`) rather than the monolithic `tf.min.js`. The full bundle includes the WebGL backend, which compiles GLSL shaders using `new Function()` — blocked by Chrome MV3's strict CSP, in the service worker as much as anywhere. The CPU-only split avoids this entirely. All tensor operations use TF.js's functional API (`tf.squeeze(t, axes)`, `tf.argMax(t, axis)`): with `tf-layers` and `tf-core` loaded as separate UMD bundles, the model's output tensors carry `tf-layers`' internal Tensor prototype, so instance methods like `.squeeze()` are absent — the functional forms operate on the shared backend registry and work regardless.

**Generalized detection** (`detector.js`). Real CAPTCHAs live in wildly varied DOM, so detection is layered from specific to speculative: (1) ~15 attribute selectors (`src`/`id`/`class`/`alt` containing captcha/verify/securimage/…), (2) container selectors (`.captcha img`, `[id*="captcha"] img`), and (3) a dimension-and-context heuristic for unlabelled images — small, wide, landscape, inside a form with a text input, near a refresh control or a "security code" label. The matching input field is found within the image's own form, skipping username/email/password fields. A debounced `MutationObserver` handles AJAX-injected CAPTCHAs and clears the solved flag when an `<img>`'s `src` is swapped, so a refreshed CAPTCHA is re-solved.

**CORS.** Content scripts run in the page's security context, so a canvas drawn from a cross-origin CAPTCHA image is *tainted* and `getImageData()` throws. Same-origin images take the fast path (content-script canvas → pixels). Cross-origin images fall back to the worker, whose `fetch()` is exempt from the page's same-origin policy via `host_permissions: ["<all_urls>"]`; it fetches the image, rasterizes it on an `OffscreenCanvas`, and reads the pixels there. Both paths draw to the model's 200×32 input, so preprocessing is identical.

**The decode.** Preprocessing converts RGBA to grayscale with the same weights as Python's `cv2.COLOR_BGR2GRAY` and normalizes to [0,1]. The CRNN produces a 50-step softmax sequence; a greedy CTC decode (reimplemented in JS) collapses repeated tokens, strips the blank, and maps indices to characters. Character class ordering — and the blank index — are loaded at runtime from `char_classes.json`, not hardcoded, so the extension's label mapping always matches the model.

> **Scope.** This solves simple text-based image CAPTCHAs resembling the training generator. It does **not** handle reCAPTCHA, hCaptcha, Cloudflare Turnstile, or slide/rotate puzzles. It also cannot reach into cross-origin `<iframe>`s (`all_frames: true` covers same-origin frames only) or read `blob:` image URLs from the worker path.
