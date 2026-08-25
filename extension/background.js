'use strict';

// Model host + CORS-exempt image fetcher.
//
// Inference lives here (not the popup) so it works hands-free, with no popup
// open. The three CPU-only TF.js bundles are imported rather than the monolithic
// tf.min.js: the full bundle's WebGL backend compiles GLSL with new Function(),
// which MV3's CSP blocks even in a service worker. The split CPU build avoids it.
//
// preprocessing.js + solver.js are shared with the (former) popup path and expose
// preprocessFromPixels() / solveFromPixels() on the worker's global scope.
importScripts(
    'lib/tf-core.min.js',
    'lib/tf-layers.min.js',
    'lib/tf-backend-cpu.min.js',
    'preprocessing.js',
    'solver.js',
);

const MODEL_W = 200;
const MODEL_H = 32;

chrome.runtime.onInstalled.addListener(() => {
    console.log('[BreakCAPTCHA] Extension installed.');
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg.action === 'solveFromPixels') {
        solveFromPixels(msg.pixels)
            .then(text => sendResponse({ ok: true, text }))
            .catch(err => sendResponse({ ok: false, error: String(err && err.message || err) }));
        return true;  // async
    }

    if (msg.action === 'solveFromUrl') {
        _solveFromUrl(msg.url)
            .then(text => sendResponse({ ok: true, text }))
            .catch(err => sendResponse({ ok: false, error: String(err && err.message || err) }));
        return true;  // async
    }
});

/**
 * Cross-origin path: the worker's fetch is exempt from the page's same-origin
 * policy (host_permissions: <all_urls>), so it can read pixels a tainted
 * page-side canvas cannot. Rasterizes to the model's 200x32 input, matching the
 * content script's same-origin draw exactly.
 */
async function _solveFromUrl(url) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`fetch ${resp.status}`);
    const blob   = await resp.blob();
    const bitmap = await createImageBitmap(blob);

    const canvas = new OffscreenCanvas(MODEL_W, MODEL_H);
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    // A fresh canvas is transparent black. Python's cv2.imread drops the alpha
    // channel entirely, so training never saw compositing — a CAPTCHA PNG with
    // transparency would composite onto black here and invert glyph polarity
    // relative to what the model was trained on. Paint white first to match.
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, MODEL_W, MODEL_H);
    ctx.drawImage(bitmap, 0, 0, MODEL_W, MODEL_H);
    bitmap.close();

    const pixels = ctx.getImageData(0, 0, MODEL_W, MODEL_H).data;
    return solveFromPixels(Array.from(pixels));
}
