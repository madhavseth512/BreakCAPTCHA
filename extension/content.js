'use strict';

// Detection + pixel extraction + input filling. No TF.js here.
//
// Inference runs in background.js, not in this script: MV3 isolates content
// scripts from the page's window, which prevents the TF.js UMD global from
// registering correctly. This script only moves pixels out and text back in.
//
// Two pixel paths:
//   same-origin  -> read the canvas directly here (fast path)
//   cross-origin -> canvas is tainted, getImageData throws; hand the URL to the
//                   background worker, whose fetch() is CORS-exempt via
//                   host_permissions.

const MODEL_W = 200;
const MODEL_H = 32;

// Solve budgets. Filling an input dispatches 'input'/'change', and some sites
// respond by refreshing the CAPTCHA — which swaps img.src, which the
// MutationObserver below treats as a new CAPTCHA to solve. Without a ceiling
// that is an unbounded fill -> refresh -> fill loop. These counters are never
// reset, so a genuine refresh still gets a few honest retries while a runaway
// page is capped.
const MAX_SOLVES_PER_IMAGE = 5;
const MAX_SOLVES_PER_PAGE = 25;

let autoSolve = true;
let scanScheduled = false;
let pageSolveCount = 0;

chrome.storage.local.get(['enabled'], (data) => {
    autoSolve = data.enabled !== false;
    if (autoSolve) scheduleScan();
});

chrome.storage.onChanged.addListener((changes) => {
    if (changes.enabled) {
        autoSolve = changes.enabled.newValue;
        if (autoSolve) scheduleScan();
    }
});

// The popup's "Solve now" button bypasses the toggle and the processed-once flag.
chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg.action === 'solveNow') {
        _solveFirst().then(sendResponse);
        return true;  // async
    }
});

function scheduleScan() {
    if (scanScheduled) return;
    scanScheduled = true;
    // Debounced: a busy page can fire hundreds of mutations per second.
    setTimeout(() => {
        scanScheduled = false;
        _runScan();
    }, 400);
}

function _runScan() {
    if (!autoSolve) return;
    for (const img of findCaptchaImages()) {
        const run = () => _processCaptcha(img).catch(err =>
            console.warn('[BreakCAPTCHA] scan failed:', err && err.message || err));
        if (img.complete && img.naturalWidth) {
            run();
        } else {
            img.addEventListener('load', run, { once: true });
        }
    }
}

/** Whether another solve is allowed for this image, and charge it if so. */
function _claimSolveBudget(img) {
    if (pageSolveCount >= MAX_SOLVES_PER_PAGE) return false;
    const used = parseInt(img.dataset.breakcaptchaSolves || '0', 10);
    if (used >= MAX_SOLVES_PER_IMAGE) return false;
    img.dataset.breakcaptchaSolves = String(used + 1);
    pageSolveCount++;
    return true;
}

async function _processCaptcha(img) {
    if (img.dataset.breakcaptchaProcessed === 'true') return;

    const input = findCaptchaInput(img);
    if (!input) return;  // Nothing to fill — solving would be pointless.

    if (!_claimSolveBudget(img)) return;

    img.dataset.breakcaptchaProcessed = 'true';

    // A rejected sendMessage (dead service worker, model load failure) used to
    // escape as an unhandled rejection with the processed flag already set, so
    // the image was silently never retried. Clear the flag on failure and let
    // the solve budget bound the retries.
    let res;
    try {
        res = await _solve(img);
    } catch (err) {
        delete img.dataset.breakcaptchaProcessed;
        console.warn('[BreakCAPTCHA] solve failed:', err && err.message || err);
        return;
    }

    if (res && res.ok) {
        _fillInput(input, res.text);
        chrome.storage.local.set({ lastResult: res.text });
    } else {
        delete img.dataset.breakcaptchaProcessed;
        if (res && res.error) console.warn('[BreakCAPTCHA] solve error:', res.error);
    }
}

/** Manual path: solve the first candidate regardless of toggle/processed state. */
async function _solveFirst() {
    const images = findCaptchaImages(true);
    if (!images.length) return { ok: false, error: 'No CAPTCHA image found on this page.' };

    const img = images[0];
    if (!img.complete || !img.naturalWidth) {
        return { ok: false, error: 'CAPTCHA image has not finished loading.' };
    }

    // Deliberately not budget-checked: this is an explicit user click, so it is
    // never the runaway case the budget exists to stop.
    let res;
    try {
        res = await _solve(img);
    } catch (err) {
        return { ok: false, error: String(err && err.message || err) };
    }

    if (res && res.ok) {
        img.dataset.breakcaptchaProcessed = 'true';
        const input = findCaptchaInput(img);
        if (input) _fillInput(input, res.text);
        chrome.storage.local.set({ lastResult: res.text });
    }
    return res;
}

/** Route to the same-origin fast path, or fall back to the worker's fetch. */
function _solve(img) {
    const pixels = _tryExtractPixels(img);
    return chrome.runtime.sendMessage(
        pixels
            ? { action: 'solveFromPixels', pixels }
            : { action: 'solveFromUrl', url: img.src }
    );
}

/**
 * Rasterize the image to the model's input size and read it back.
 * Returns null if the canvas is tainted by a cross-origin image.
 *
 * The 200x32 draw does the resize here rather than in a tensor op, so both this
 * path and the worker's OffscreenCanvas path feed the model identically.
 */
function _tryExtractPixels(img) {
    try {
        const canvas = document.createElement('canvas');
        canvas.width  = MODEL_W;
        canvas.height = MODEL_H;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        // A fresh canvas is transparent black. Python's cv2.imread drops the alpha
        // channel entirely, so training never saw compositing — a CAPTCHA PNG with
        // transparency would composite onto black here and invert glyph polarity
        // relative to what the model was trained on. Paint white first to match.
        ctx.fillStyle = '#fff';
        ctx.fillRect(0, 0, MODEL_W, MODEL_H);
        ctx.drawImage(img, 0, 0, MODEL_W, MODEL_H);
        // Throws SecurityError if tainted.
        const data = ctx.getImageData(0, 0, MODEL_W, MODEL_H).data;
        // sendMessage JSON-serializes, which would turn a typed array into an
        // object — hand it over as a plain Array.
        return Array.from(data);
    } catch (e) {
        return null;
    }
}

/**
 * React/Vue track their own value state and ignore a plain `input.value = x`.
 * Going through the native setter makes the change stick before the events fire.
 */
function _fillInput(input, value) {
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
    setter.call(input, value);
    input.dispatchEvent(new Event('input',  { bubbles: true }));
    input.dispatchEvent(new Event('change', { bubbles: true }));
}

// Catch two dynamic cases:
//   * AJAX-injected CAPTCHAs (new nodes) — one-time scans miss these.
//   * CAPTCHA refresh, which swaps an <img>'s src in place. Clearing the
//     processed flag on a src change lets the new image be solved afresh.
const observer = new MutationObserver((mutations) => {
    if (!autoSolve) return;
    let rescan = false;
    for (const m of mutations) {
        if (m.type === 'attributes' && m.target.tagName === 'IMG') {
            delete m.target.dataset.breakcaptchaProcessed;
            rescan = true;
        } else if (m.addedNodes.length > 0) {
            rescan = true;
        }
    }
    if (rescan) scheduleScan();
});
if (document.body) {
    observer.observe(document.body, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ['src'],
    });
}
