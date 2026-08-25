/**
 * Render labelled CAPTCHAs with `svg-captcha` — a real npm package deployed in
 * production Express backends — and rasterise them with headless Chrome.
 *
 * This is the furthest generator from the training distribution in the suite:
 * the glyphs are vector outlines drawn by Chrome's own rasteriser, not PIL, so
 * the anti-aliasing, stroke weight and noise model all differ from anything the
 * model has seen.
 *
 * Uses puppeteer-core against the system Chrome rather than puppeteer's own
 * Chromium download — Chrome is already installed for the extension work.
 *
 * Usage:
 *   node render_svg_captcha.mjs --out sets/svg_captcha --count 300 --seed 123
 */

import fs from 'node:fs';
import path from 'node:path';
import svgCaptcha from 'svg-captcha';
import puppeteer from 'puppeteer-core';

const CHARSET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ';
const WIDTH = 200;
const HEIGHT = 80;

const CHROME_PATHS = [
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
];

function parseArgs() {
    const a = process.argv.slice(2);
    const get = (flag, dflt) => {
        const i = a.indexOf(flag);
        return i >= 0 && a[i + 1] ? a[i + 1] : dflt;
    };
    return {
        out: get('--out', 'sets/svg_captcha'),
        count: parseInt(get('--count', '300'), 10),
        seed: parseInt(get('--seed', '123'), 10),
        length: parseInt(get('--length', '4'), 10),
    };
}

/** Deterministic PRNG (mulberry32) so runs are reproducible across machines. */
function mulberry32(seed) {
    return function () {
        seed |= 0;
        seed = (seed + 0x6D2B79F5) | 0;
        let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

function findChrome() {
    for (const p of CHROME_PATHS) if (fs.existsSync(p)) return p;
    throw new Error(`Chrome not found. Looked in:\n  ${CHROME_PATHS.join('\n  ')}`);
}

async function main() {
    const { out, count, seed, length } = parseArgs();
    fs.mkdirSync(out, { recursive: true });
    const rand = mulberry32(seed);

    // svg-captcha picks its own text; we drive the label ourselves so the
    // filename convention ({LABEL}_{index}.png) matches the rest of the project.
    const items = [];
    for (let i = 0; i < count; i++) {
        let text = '';
        for (let k = 0; k < length; k++) {
            text += CHARSET[Math.floor(rand() * CHARSET.length)];
        }
        // Width scales with length for the same reason the Python generators do:
        // a fixed 200px canvas clips labels longer than four characters.
        const width = Math.max(WIDTH, (WIDTH / 4) * text.length);
        const svg = svgCaptcha(text, {
            width,
            height: HEIGHT,
            noise: 1 + Math.floor(rand() * 3),
            color: true,
            background: '#ffffff',
        });
        items.push({ text, svg, index: i });
    }

    const browser = await puppeteer.launch({
        executablePath: findChrome(),
        headless: 'new',
        args: ['--no-sandbox', '--disable-gpu', '--hide-scrollbars'],
    });

    try {
        const page = await browser.newPage();
        await page.setViewport({ width: WIDTH, height: HEIGHT, deviceScaleFactor: 1 });

        for (const { text, svg, index } of items) {
            // One SVG per navigation keeps each screenshot exactly WIDTH x HEIGHT
            // with no layout bleed between samples.
            const width = Math.max(WIDTH, (WIDTH / 4) * text.length);
            await page.setViewport({ width, height: HEIGHT, deviceScaleFactor: 1 });
            await page.setContent(
                `<!doctype html><style>
                   html,body{margin:0;padding:0;width:${width}px;height:${HEIGHT}px;
                             overflow:hidden;background:#fff}
                   svg{display:block}
                 </style>${svg}`,
                { waitUntil: 'load' },
            );
            const file = path.join(out, `${text}_${String(index).padStart(5, '0')}.png`);
            await page.screenshot({ path: file, type: 'png' });

            if ((index + 1) % 50 === 0) {
                console.log(`  rendered ${index + 1}/${count}`);
            }
        }
    } finally {
        await browser.close();
    }

    console.log(`svg_captcha: ${count} images -> ${out}`);
}

main().catch((e) => {
    console.error('render_svg_captcha failed:', e.message);
    process.exit(1);
});
