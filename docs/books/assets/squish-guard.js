/*
 * Squish form guard: Cloudflare Turnstile bot check for every squish.run/books form.
 *
 * Usage, inside a submit handler:
 *   SquishGuard.token(form).then(function (token) { payload.cfToken = token; ... });
 *   SquishGuard.token(form, "contact") for the contact form.
 *
 * Each token carries an action ("signup" by default, or "contact"), and the
 * Apps Script only accepts a token whose action matches the request type.
 * A fresh widget is rendered for every submit, so a retry never reuses a token.
 *
 * SITE_KEY is Turnstile's public site key (safe to publish). While it is empty
 * the check is off: token() resolves to "" straight away and no Cloudflare
 * script loads. The Apps Script verifies the token once its TURNSTILE_SECRET
 * script property is set (see tools/subscribe-apps-script.gs).
 *
 * The widget uses appearance "interaction-only", so most visitors never see it.
 * A visitor who needs a challenge sees a small box inside the form.
 */
(function () {
  "use strict";

  var SITE_KEY = "0x4AAAAAAG4QJoAs4uyfQp2n";
  var API_URL = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit&onload=__squishGuardReady";
  var TIMEOUT_MS = 30000;
  var loading = null;

  function load() {
    if (!SITE_KEY) {
      return Promise.resolve(null);
    }
    if (loading) {
      return loading;
    }
    loading = new Promise(function (resolve) {
      window.__squishGuardReady = function () { resolve(window.turnstile || null); };
      var script = document.createElement("script");
      script.src = API_URL;
      script.async = true;
      script.defer = true;
      script.onerror = function () {
        console.warn("[squish-guard] Turnstile script failed to load");
        resolve(null);
      };
      document.head.appendChild(script);
    });
    return loading;
  }

  /** Resolves to a fresh one-time token for this form, or "" if unavailable. */
  var ACTIONS = { signup: true, contact: true };

  function token(form, action) {
    var widgetAction = ACTIONS[action] ? action : "signup";
    return load().then(function (turnstile) {
      if (!turnstile || !form) {
        return "";
      }
      return new Promise(function (resolve) {
        var box = form.querySelector(".squish-guard");
        if (!box) {
          box = document.createElement("div");
          box.className = "squish-guard";
          box.style.margin = "8px 0";
          form.appendChild(box);
        }
        if (box.getAttribute("data-widget")) {
          try { turnstile.remove(box.getAttribute("data-widget")); } catch (err) { console.warn("[squish-guard] remove failed:", err); }
        }
        var done = false;
        function finish(value) {
          if (!done) {
            done = true;
            clearTimeout(timer);
            resolve(value || "");
          }
        }
        var timer = setTimeout(function () { finish(""); }, TIMEOUT_MS);
        try {
          var id = turnstile.render(box, {
            sitekey: SITE_KEY,
            action: widgetAction,
            appearance: "interaction-only",
            callback: function (value) { finish(value); },
            "error-callback": function () { finish(""); return true; },
            "expired-callback": function () { finish(""); }
          });
          box.setAttribute("data-widget", id);
        } catch (err) {
          console.warn("[squish-guard] render failed:", err);
          finish("");
        }
      });
    });
  }

  // Warm up the Cloudflare script as soon as someone starts typing in a form.
  if (SITE_KEY) {
    document.addEventListener("focusin", function onFocus(event) {
      if (event.target && event.target.form) {
        document.removeEventListener("focusin", onFocus);
        load();
      }
    });
  }

  // The free PDFs live in Google Drive, not in this public repo. A successful
  // sign-up answers with their links (reply.downloads); this builds the link,
  // or returns "" when the reply has none (the email still carries them).
  function download(reply, key, text, cls) {
    var url = reply && reply.downloads && reply.downloads[key];
    if (typeof url !== "string" || !/^https:\/\/(drive|docs)\.google\.com\/[^\s"'<>]+$/.test(url)) { return ""; }
    return '<a class="' + (cls || "download") + '" href="' + url + '" target="_blank" rel="noopener">' + text + "</a>";
  }

  window.SquishGuard = { token: token, download: download, enabled: function () { return !!SITE_KEY; } };
})();
