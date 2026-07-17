'use strict';

// Generalized CAPTCHA detection. Loaded before content.js (see manifest) so
// findCaptchaImages() / findCaptchaInput() are available to it.
//
// Real CAPTCHAs live in wildly varied DOM structures, so detection is layered
// from specific to speculative:
//   1. attribute selectors  — the site names its CAPTCHA (high confidence)
//   2. container selectors  — the wrapper names it, the <img> doesn't
//   3. dimension/context heuristics — nothing is named; judge by shape + context
// Layer 3 only runs when 1 and 2 find nothing, so a named CAPTCHA never competes
// with a guessed one.

const ATTRIBUTE_SELECTORS = [
    'img[src*="captcha" i]',
    'img[src*="verify" i]',
    'img[src*="verification" i]',
    'img[src*="security_code" i]',
    'img[src*="securimage" i]',
    'img[src*="validate" i]',
    'img[src*="vcode" i]',
    'img[src*="authcode" i]',
    'img[src*="checkcode" i]',
    'img[id*="captcha" i]',
    'img[class*="captcha" i]',
    'img[alt*="captcha" i]',
    'img[alt*="verification code" i]',
    'img[name*="captcha" i]',
    'img[title*="captcha" i]',
];

const CONTAINER_SELECTORS = [
    '.captcha img',
    '#captcha img',
    '.captcha-image img',
    '.captchaimg img',
    '.verification-image img',
    '.verify-code img',
    '[class*="captcha" i] img',
    '[id*="captcha" i] img',
];

// Text inputs a CAPTCHA answer could plausibly go into.
const TEXT_INPUT_SELECTOR = 'input[type="text"], input[type="tel"], input:not([type])';

// Fields that are obviously something else, even inside a CAPTCHA form.
const NON_CAPTCHA_FIELD = /user|email|pass|phone|name|address|search|city|zip/i;

function _collect(selectorList) {
    const found = new Set();
    for (const sel of selectorList) {
        try {
            document.querySelectorAll(sel).forEach(img => found.add(img));
        } catch (e) {
            // Selector unsupported in this browser — skip it, keep the rest.
        }
    }
    return found;
}

/** Judge an unlabelled <img> by shape and surroundings. */
function _heuristicMatch(img) {
    const w = img.naturalWidth || img.width || 0;
    const h = img.naturalHeight || img.height || 0;

    // Text CAPTCHAs are small, wide, and clearly landscape.
    if (w < 80 || w > 400) return false;
    if (h < 25 || h > 150) return false;
    if (w / h < 1.3) return false;

    // A CAPTCHA you can't answer isn't worth solving: require a form with a text input.
    const form = img.closest('form');
    if (!form) return false;
    if (form.querySelectorAll(TEXT_INPUT_SELECTOR).length === 0) return false;

    // Signal: a refresh/reload control sits near the image.
    const scope = img.parentElement && (img.parentElement.parentElement || img.parentElement);
    const hasRefreshSignal = !!(scope && scope.querySelector(
        'a[href*="refresh" i], a[href*="reload" i], [onclick*="captcha" i], ' +
        '[class*="refresh" i], [class*="reload" i], img[src*="refresh" i], img[src*="reload" i]'
    ));

    // Signal: a label in the form talks about codes/characters.
    const hasLabelSignal = [...form.querySelectorAll('label')].some(l => {
        const t = (l.textContent || '').toLowerCase();
        return t.includes('captcha') || t.includes('verification') ||
               t.includes('security code') || t.includes('code above') ||
               t.includes('characters');
    });

    return hasRefreshSignal || hasLabelSignal;
}

/**
 * Candidate CAPTCHA images on the page.
 * @param {boolean} includeProcessed  Re-include images already solved once
 *                                    (used by the popup's manual re-solve).
 * @returns {HTMLImageElement[]}
 */
function findCaptchaImages(includeProcessed = false) {
    const candidates = new Set();

    _collect(ATTRIBUTE_SELECTORS).forEach(img => candidates.add(img));
    _collect(CONTAINER_SELECTORS).forEach(img => candidates.add(img));

    if (candidates.size === 0) {
        document.querySelectorAll('img').forEach(img => {
            if (_heuristicMatch(img)) candidates.add(img);
        });
    }

    return [...candidates].filter(img => {
        if (!includeProcessed && img.dataset.breakcaptchaProcessed === 'true') return false;
        return (img.naturalWidth || img.width || 0) >= 40;
    });
}

/**
 * The input field belonging to a specific CAPTCHA image. Scoped to the image's
 * own form so a login page's username/password fields are never filled.
 * @param {HTMLImageElement} captchaImg
 * @returns {HTMLInputElement|null}
 */
function findCaptchaInput(captchaImg) {
    const form = captchaImg.closest('form');

    if (form) {
        // Named for what it is.
        const named = form.querySelector(
            'input[name*="captcha" i], input[id*="captcha" i], ' +
            'input[name*="verify" i], input[name*="code" i], ' +
            'input[name*="vcode" i], input[placeholder*="captcha" i], ' +
            'input[placeholder*="code" i]'
        );
        if (named) return named;

        // Otherwise the text input nearest the image, ignoring obvious non-CAPTCHA fields.
        const inputs = [...form.querySelectorAll(TEXT_INPUT_SELECTOR)]
            .filter(i => !NON_CAPTCHA_FIELD.test(`${i.name} ${i.id} ${i.placeholder || ''}`));
        if (inputs.length === 1) return inputs[0];
        if (inputs.length > 1) return _nearestFollowing(captchaImg, inputs);
    }

    // No form: walk up a few levels looking for any text input.
    let el = captchaImg.parentElement;
    for (let depth = 0; el && depth < 5; depth++) {
        const input = el.querySelector(TEXT_INPUT_SELECTOR);
        if (input) return input;
        el = el.parentElement;
    }

    return null;
}

/** The first candidate after the image in document order, else the last before it. */
function _nearestFollowing(img, inputs) {
    const following = inputs.filter(i =>
        img.compareDocumentPosition(i) & Node.DOCUMENT_POSITION_FOLLOWING
    );
    return following.length ? following[0] : inputs[inputs.length - 1];
}
