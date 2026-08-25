"""
Build the detection test corpus: realistic pages plus the ground truth for each.

detector.js was written against real-world DOM variety but had never been
measured against any of it. These pages reproduce the markup of CAPTCHA
deployments that actually exist, including the two cases that break naive
detectors:

  * django-simple-captcha ships a HIDDEN key field (`captcha_0`) beside the
    visible answer field (`captcha_1`). Both match on name; filling the hidden
    one silently breaks the form.
  * Checkout forms contain `zipcode` / `promo_code` / `country_code`, all of
    which match a weak `input[name*="code"]` selector and all of which usually
    appear BEFORE the real CAPTCHA field.

One page (`no_captcha.html`) contains no CAPTCHA at all. Detecting anything
there is a false positive, which is the failure mode that matters most for an
extension that runs on every page with auto-solve on by default.

Usage:
    python -m benchmark.build_pages
"""

import os
import io
import json

D = os.path.dirname(os.path.abspath(__file__))
PAGES = os.path.join(D, "pages")

HEAD = (
    '<!doctype html><html lang="en"><head><meta charset="utf-8">'
    '<title>{t}</title><style>body{{font-family:system-ui;padding:30px}}'
    'form{{max-width:420px}}input{{display:block;margin:8px 0;padding:6px;width:100%}}'
    'img{{display:block;margin:10px 0}}</style></head><body>'
)
FOOT = "</body></html>"

P = {}

P["securimage_demo.html"] = HEAD.format(t="Securimage Demo") + """
<h2>Contact form</h2>
<form method="post" action="#">
  <label for="name_f">Your name</label>
  <input type="text" id="name_f" name="name">
  <label for="email_f">Email</label>
  <input type="text" id="email_f" name="email">
  <div>
    <img id="captcha_image" src="assets/captcha_img.png" width="200" height="80" alt="CAPTCHA Image">
    <a href="#" onclick="return false">[ Different Image ]</a>
  </div>
  <label for="captcha_code">Enter the code above</label>
  <input type="text" name="captcha_code" id="captcha_code" autocomplete="off" maxlength="6">
  <input type="submit" value="Send">
</form>""" + FOOT

P["django_simple_captcha.html"] = HEAD.format(t="Django Form") + """
<h2>Register</h2>
<form method="post">
  <label for="id_username">Username</label>
  <input type="text" name="username" id="id_username">
  <label for="id_captcha_1">Captcha</label>
  <img class="captcha" src="assets/django_field.png" width="200" height="80" alt="captcha">
  <input type="hidden" name="captcha_0" id="id_captcha_0" value="a1b2c3d4e5">
  <input type="text" name="captcha_1" id="id_captcha_1" autocomplete="off">
  <input type="submit" value="Register">
</form>""" + FOOT

P["checkout_zipcode_trap.html"] = HEAD.format(t="Checkout") + """
<h2>Checkout</h2>
<form method="post">
  <label for="zip_f">ZIP code</label>
  <input type="text" id="zip_f" name="zipcode" placeholder="ZIP code">
  <label for="promo_f">Promo code</label>
  <input type="text" id="promo_f" name="promo_code" placeholder="Promo code">
  <label for="country_f">Country code</label>
  <input type="text" id="country_f" name="country_code">
  <div>
    <img id="captchaimg" src="assets/captcha_img.png" width="200" height="80" alt="verification">
  </div>
  <label for="cap_f">Verification</label>
  <input type="text" id="cap_f" name="captcha">
  <input type="submit" value="Place order">
</form>""" + FOOT

P["login_form.html"] = HEAD.format(t="Login") + """
<h2>Sign in</h2>
<form method="post">
  <input type="text" name="username" placeholder="Username">
  <input type="password" name="password" placeholder="Password">
  <img class="captcha-image" src="assets/captcha_img.png" width="200" height="80" alt="captcha">
  <input type="text" name="captcha_answer" placeholder="Enter code">
  <input type="submit" value="Log in">
</form>""" + FOOT

P["ajax_injected.html"] = HEAD.format(t="AJAX Injected") + """
<h2>Support request</h2>
<form method="post" id="f">
  <input type="text" name="subject" placeholder="Subject">
  <div id="slot"><em>loading verification...</em></div>
  <input type="submit" value="Submit">
</form>
<script>
  setTimeout(function () {
    document.getElementById('slot').innerHTML =
      '<img id="captcha_image" src="assets/captcha_img.png" width="200" height="80" alt="captcha">' +
      '<input type="text" name="captcha_code" id="captcha_code">';
  }, 400);
</script>""" + FOOT

P["heuristic_unlabelled.html"] = HEAD.format(t="Unlabelled Challenge") + """
<h2>Subscribe</h2>
<form method="post">
  <input type="text" name="subscriber_email" placeholder="Email">
  <div class="challenge-box">
    <div>
      <img src="assets/challenge.png" width="200" height="80" alt="">
      <a href="?refresh=1" class="reload-link">Reload image</a>
    </div>
  </div>
  <label for="ans">Enter the characters shown above</label>
  <input type="text" id="ans" name="answer" autocomplete="off">
  <input type="submit" value="Subscribe">
</form>""" + FOOT

P["phpbb_confirm.html"] = HEAD.format(t="Board Registration") + """
<h2>Registration</h2>
<form method="post">
  <input type="text" name="username">
  <div class="panel">
    <div class="confirm-row">
      <img src="assets/confirm_code.png" width="200" height="80" alt="">
      <a href="#" class="reload-link"><img src="assets/reload_icon.png" width="16" height="16" alt="reload"></a>
    </div>
  </div>
  <label for="cc">Confirmation code</label>
  <input type="text" id="cc" name="confirm_code">
  <input type="submit" value="Submit">
</form>""" + FOOT

P["no_captcha.html"] = HEAD.format(t="Blog") + """
<h2>Latest posts</h2>
<form method="get" action="/search">
  <input type="text" name="search" placeholder="Search the blog">
  <input type="submit" value="Go">
</form>
<img src="assets/banner.png" width="600" height="100" alt="Site banner">
<p>Some article text.</p>
<img src="assets/photo.png" width="300" height="200" alt="A photo">
<form method="post" action="/comment">
  <input type="text" name="author_name" placeholder="Your name">
  <input type="text" name="author_email" placeholder="Email">
  <input type="submit" value="Post comment">
</form>""" + FOOT

MANIFEST = [
    {"file": "securimage_demo.html",
     "desc": "Securimage (PHP) standard markup",
     "expectImageId": "captcha_image", "expectInputId": "captcha_code"},
    {"file": "django_simple_captcha.html",
     "desc": "django-simple-captcha; hidden captcha_0 decoy field",
     "expectImageClass": "captcha", "expectInputId": "id_captcha_1"},
    {"file": "checkout_zipcode_trap.html",
     "desc": "B4 regression: zipcode/promo_code/country_code precede the real field",
     "expectImageId": "captchaimg", "expectInputId": "cap_f"},
    {"file": "login_form.html",
     "desc": "Login form; username/password must never be filled",
     "expectImageClass": "captcha-image", "expectInputName": "captcha_answer"},
    {"file": "ajax_injected.html",
     "desc": "CAPTCHA injected after 400ms (MutationObserver path)",
     "expectImageId": "captcha_image", "expectInputId": "captcha_code", "waitMs": 900},
    {"file": "heuristic_unlabelled.html",
     "desc": "Nothing named captcha; layer-3 heuristic only",
     "expectImageSrcContains": "challenge.png", "expectInputId": "ans"},
    {"file": "phpbb_confirm.html",
     "desc": "phpBB-style confirm_code; image has no identifying attributes",
     "expectImageSrcContains": "confirm_code.png", "expectInputId": "cc"},
    {"file": "no_captcha.html",
     "desc": "Ordinary page - ANY detection here is a false positive",
     "expectImageId": None, "expectInputId": None},
]


def main():
    os.makedirs(PAGES, exist_ok=True)
    for name, body in P.items():
        io.open(os.path.join(PAGES, name), "w", encoding="utf-8", newline="\n").write(body)
    io.open(os.path.join(PAGES, "manifest.json"), "w", encoding="utf-8", newline="\n").write(
        json.dumps(MANIFEST, indent=2)
    )
    print(f"Wrote {len(P)} pages + manifest -> {PAGES}")
    for m in MANIFEST:
        print(f"  {m['file']:<32} {m['desc']}")


if __name__ == "__main__":
    main()
