/**
 * Preprocessing parity: does the extension feed the model what training fed it?
 *
 * Python resizes with cv2.INTER_AREA — a true area-average downsample — then
 * converts to grayscale. The extension draws the image into a 200x32 canvas and
 * reads it back, and Chrome's canvas downscaler is a bilinear-style filter, not
 * an area average. At a 2.5x vertical reduction those disagree.
 *
 * The reported accuracy is measured on INTER_AREA inputs. If the canvas path
 * produces materially different pixels, the extension is running the model
 * slightly off-distribution and the headline number does not describe it. This
 * is invisible without measuring, which is the point of measuring.
 *
 * Method: rasterise each image through the real canvas path in headless Chrome
 * (the same drawImage + getImageData + grayscale-weights code content.js uses),
 * dump the resulting grayscale vector, and compare against the Python vector
 * from preprocess.load_and_preprocess for the same file.
 *
 * Usage:
 *   node parity_check.mjs --dir <image-dir> --out <json> [--limit N]
 */

import fs from 'node:fs';
import path from 'node:path';
import url from 'node:url';
import puppeteer from 'puppeteer-core';

const MODEL_W = 200;
const MODEL_H = 32;

const CHROME_PATHS = [
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
];

function findChrome() {
    for (const p of CHROME_PATHS) if (fs.existsSync(p)) return p;
    throw new Error('Chrome not found');
}

function arg(flag, dflt) {
    const i = process.argv.indexOf(flag);
    return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : dflt;
}

async function main() {
    const dir = path.resolve(arg('--dir', 'sets/captcha_baseline'));
    const outPath = path.resolve(arg('--out', 'results/parity_js.json'));
    const limit = parseInt(arg('--limit', '100'), 10);

    const files = fs.readdirSync(dir)
        .filter(f => f.toLowerCase().endsWith('.png'))
        .sort()
        .slice(0, limit);

    const browser = await puppeteer.launch({
        executablePath: findChrome(),
        headless: 'new',
        args: ['--no-sandbox', '--allow-file-access-from-files'],
    });

    const out = {};
    try {
        const page = await browser.newPage();

        // The page must be served FROM the image directory. On an about:blank
        // origin, file:// image loads are opaque and img.decode() throws
        // "The source image cannot be decoded" — so host a blank page next to
        // the images and let src resolve same-origin.
        const hostFile = path.join(dir, '_parity_host.html');
        fs.writeFileSync(hostFile, '<!doctype html><meta charset="utf-8"><title>parity</title>');
        await page.goto(url.pathToFileURL(hostFile).href, { waitUntil: 'load' });

        for (const f of files) {
            const fileUrl = url.pathToFileURL(path.join(dir, f)).href;

            const gray = await page.evaluate(async (src, W, H) => {
                const img = new Image();
                img.src = src;
                await img.decode();

                // Exactly what content.js._tryExtractPixels does, including the
                // white fill that keeps transparent PNGs from inverting.
                const canvas = document.createElement('canvas');
                canvas.width = W;
                canvas.height = H;
                const ctx = canvas.getContext('2d', { willReadFrequently: true });
                ctx.fillStyle = '#fff';
                ctx.fillRect(0, 0, W, H);
                ctx.drawImage(img, 0, 0, W, H);
                const px = ctx.getImageData(0, 0, W, H).data;

                // Same grayscale weights as preprocessing.js / cv2.COLOR_BGR2GRAY.
                const g = new Array(W * H);
                for (let i = 0; i < W * H; i++) {
                    g[i] = (0.299 * px[i * 4] + 0.587 * px[i * 4 + 1]
                        + 0.114 * px[i * 4 + 2]) / 255;
                }
                return g;
            }, fileUrl, MODEL_W, MODEL_H);

            out[f] = gray;
        }
    } finally {
        await browser.close();
        const hostFile = path.join(dir, '_parity_host.html');
        if (fs.existsSync(hostFile)) fs.unlinkSync(hostFile);
    }

    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, JSON.stringify(out));
    console.log(`canvas-path grayscale for ${Object.keys(out).length} images -> ${outPath}`);
}

main().catch(e => { console.error('parity_check failed:', e); process.exit(1); });
