# Detection Results

`detector.js` run against the page corpus in headless Chrome. Each page
asserts both halves of the job: the right `<img>` **and** the right
`<input>`. `no_captcha.html` asserts that nothing is detected at all.

| Page | Image | Input | Result | What it covers |
|---|:--:|:--:|:--:|---|
| `securimage_demo.html` | ok | ok | **PASS** | Securimage (PHP) standard markup |
| `django_simple_captcha.html` | ok | ok | **PASS** | django-simple-captcha; hidden captcha_0 decoy field |
| `checkout_zipcode_trap.html` | ok | ok | **PASS** | B4 regression: zipcode/promo_code/country_code precede the real field |
| `login_form.html` | ok | ok | **PASS** | Login form; username/password must never be filled |
| `ajax_injected.html` | ok | ok | **PASS** | CAPTCHA injected after 400ms (MutationObserver path) |
| `heuristic_unlabelled.html` | ok | ok | **PASS** | Nothing named captcha; layer-3 heuristic only |
| `phpbb_confirm.html` | ok | ok | **PASS** | phpBB-style confirm_code; image has no identifying attributes |
| `no_captcha.html` | ok | ok | **PASS** | Ordinary page - ANY detection here is a false positive |

**8/8 pages fully correct** — precision 100.0%, recall 100.0% (0 false positives).
