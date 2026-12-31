/**
 * Squish Subscribers web hook (Google Apps Script).
 *
 * Receives sign-ups from squish.run/books (the Join the Squish List page, the
 * chart pages and the free printables form), keeps the "Squish Subscribers"
 * Google Sheet up to date, sends each new person a welcome email with the free
 * coloring pages (and, for Squish List subscribers, the free story How Squish
 * Met Lilyan), gives every email a working unsubscribe link, and emails Wes on
 * new sign-ups.
 *
 * Security (hardened Dec 19, 2026 after probe sign-ups on Dec 18):
 *   - Every value is cleaned before it reaches the sheet, and any text that
 *     could start a formula (= + - @, tab, CR, or their full-width forms) is
 *     written with a leading apostrophe, so it is always stored as plain text.
 *     This blocks =IMPORTXML / =IMPORTDATA / =IMAGE data-theft formulas.
 *   - Strict email check: one plain address only. No commas, quotes, spaces,
 *     angle brackets or line breaks, so no extra recipients can ride along.
 *   - First name: letters, spaces, hyphens and apostrophes only, 40 characters.
 *     It never goes into an email subject.
 *   - Source must be a short tag; Page must be a squish.run/books address.
 *   - Requests carrying formulas, mail-header text (To:, Bcc:), links or markup
 *     are dropped silently (the caller still sees ok, so a scanner learns
 *     nothing) and counted. LIMITS.suspiciousPerHour of them in an hour pause
 *     all outgoing email for six hours and send Wes one alert.
 *   - Throwaway inbox and reserved test domains (mailinator.com, example.com,
 *     webhook.site, ...) are dropped silently.
 *   - Rate limits: welcome emails per hour and per day, sign-ups per hour,
 *     alert emails to Wes per day, and the same address is ignored for six
 *     hours after it signs up. Welcome emails also stop while fewer than
 *     LIMITS.quotaReserve Apps Script email sends are left for the day.
 *   - An unsubscribed address can't be resubscribed through the web form.
 *   - Unsubscribe links are HMAC-signed and compared in constant time.
 *   - Kill switch: Project Settings > Script properties > PAUSED = true stops
 *     all sign-up processing at once, with no redeploy.
 *   - Bot check (added Dec 19, 2026): once the TURNSTILE_SECRET script property
 *     is set, every sign-up and contact message must carry a valid Cloudflare
 *     Turnstile token issued for squish.run, with action "signup" for sign-ups
 *     or "contact" for contact messages. Tokens are single-use: Cloudflare
 *     rejects a replayed token. Without the property the check is
 *     off, so the script can be deployed before the site sends tokens.
 *   - Contact form: messages from the squish.run/books contact form come here
 *     too (purpose "contact") and are emailed to Wes with the same checks,
 *     a per-address cooldown and a daily cap. Nothing is written to the sheet.
 *
 * Setup (once, and again after every change to this file):
 *   1. Open the "Squish Subscribers" sheet > Extensions > Apps Script.
 *   2. Replace the editor contents with this file and click Save.
 *   3. Deploy > Manage deployments > Edit (pencil) > Version: New version > Deploy.
 *      Keep "Execute as: Me" and "Who has access: Anyone". The /exec URL stays
 *      the same, so the website does not need to change.
 *   4. Run testSetup() once from the editor and approve the permissions prompt.
 *   5. Run findSuspiciousRows() from the editor. It only reads the sheet and
 *      logs every row that holds a formula or probe-style text, so you can
 *      delete those rows by hand.
 *
 * Sender.net (the email platform for the Squish List):
 *   - In Sender: Account settings > API access tokens > Create API token.
 *   - In Apps Script: Project Settings (gear) > Script properties > Add
 *     property: name SENDER_TOKEN, value = the token. Never paste the token
 *     into this file or into GitHub.
 *   - New Squish List subscribers are then added to the Sender group below,
 *     which starts the Sender welcome automation. Sender adds count against the
 *     same welcome limits, so a flood can't burn the Sender account either.
 *
 * Meta lead ads (free, no Zapier):
 *   - importMetaLeads() reads new leads from the Meta instant form every 5
 *     minutes and treats each one like a web sign-up with consent: a sheet row
 *     (source "meta"), the Sender group, and the welcome rules above.
 *   - Setup: add META_PAGE_TOKEN and META_FORM_ID, run testMetaLeads() once to
 *     see the lead count without saving anything, then run
 *     installMetaLeadsTrigger() once and approve the permissions prompt.
 *   - If Meta refuses the token, Wes gets one alert a day until it is fixed.
 *   - Each Meta row also records which ad set, ad and campaign brought the
 *     sign-up, the platform (Facebook or Instagram), whether it was unpaid
 *     ("Organic"), Meta's sign-up time and the Meta IDs. Run
 *     backfillMetaLeadDetails() once to fill these for older rows; set the
 *     optional META_OLD_FORM_IDS property to include earlier forms.
 *
 * Required script properties:
 *   POSTAL_ADDRESS         the mailing address printed in every welcome email
 *                          (CAN-SPAM). It lives only here, never in GitHub.
 *                          Until it is set, welcome emails are held.
 *   DOWNLOAD_LINKS         JSON with the share links of the free PDFs, kept in
 *                          Google Drive (never in GitHub, which is public), e.g.
 *                          {"story":"https://drive.google.com/file/d/.../view",
 *                           "coloring":"...","potty":"...","bedtime":"...","brushing":"...",
 *                           "kit":"..."}
 *                          story and coloring are needed for welcome emails; until
 *                          they are set, welcome emails are held. A successful
 *                          sign-up answers with the links the page needs, so the
 *                          links never appear in the public site code.
 *
 * Optional script properties:
 *   TURNSTILE_SECRET       Cloudflare Turnstile secret key; turns the bot check on.
 *   PAUSED                 "true" stops all processing (answers ok, does nothing).
 *   EXTRA_BLOCKED_DOMAINS  comma-separated domains to drop, e.g. "spam.io,bad.net".
 *   META_PAGE_TOKEN        Page access token for the Learning with Squish Page, with the
 *                          leads_retrieval permission (see "Meta lead ads" below).
 *                          Never paste it into this file or into GitHub.
 *   META_FORM_ID           ID of the Meta instant form whose leads join the Squish List.
 *   META_LEADS_SINCE       Set by the script: Unix time of the newest lead imported.
 *   SENDER_SENDS_WELCOME   "true" once the Sender welcome automation is active.
 *                          Then a subscriber added to Sender gets only Sender's
 *                          welcome, and this script stops sending its own Gmail
 *                          welcome to them (no double welcome). If the Sender add
 *                          fails, the Gmail welcome still goes out as a backup.
 *
 * Sheet columns: Timestamp | First name | Email | Source | Page | Consent | Status | Welcome sent
 *   | Ad set | Ad | Campaign | Platform | Organic | Meta time | Lead ID | Ad ID | Ad set ID
 *   | Campaign ID | Form ID   (these are filled only for Meta lead form sign-ups)
 * Status values: Subscribed, Printables only, Unsubscribed.
 * "Welcome sent" holds the send time, or "Held (limits)" when a limit or a
 * pause stopped the email. Held Meta sign-ups are retried on later imports;
 * send the others by hand if the person looks real.
 */

var NOTIFY_EMAIL = "wesleyscholl@gmail.com";
var SENDER_NAME = "Wes from Learning with Squish";
// The postal address is read from the POSTAL_ADDRESS script property (see the header).
var SITE = "https://squish.run/books/";
// The free PDFs live in Google Drive; their links come from the DOWNLOAD_LINKS
// script property (see the header), never from this file.
var DOWNLOAD_KEYS = ["story", "coloring", "potty", "bedtime", "brushing", "kit"];
var PRINTABLES_KEYS = ["coloring"]; // what a printables-only request may download
var SENDER_GROUP_ID = "egGW5G"; // Sender group ID for the Squish List
var SHEET_NAME = ""; // empty = first sheet tab
var TIME_ZONE = "America/New_York";
var HEADERS = ["Timestamp", "First name", "Email", "Source", "Page", "Consent", "Status", "Welcome sent",
  "Ad set", "Ad", "Campaign", "Platform", "Organic", "Meta time", "Lead ID", "Ad ID", "Ad set ID",
  "Campaign ID", "Form ID"];
var COL = { email: 3, consent: 6, status: 7, welcome: 8, adset: 9, ad: 10, leadId: 15 };
var META_DETAIL_COUNT = 11; // columns "Ad set" through "Form ID"
var HELD = "Held (limits)";

var LIMITS = {
  welcomePerHour: 60,        // welcome emails (or Sender adds) per hour
  welcomePerDay: 200,        // welcome emails (or Sender adds) per day
  signupsPerHour: 60,        // past this, emails pause; past 4x, sign-ups are dropped
  alertsPerDay: 20,          // problem alerts to Wes per day (plus one "limit reached" note)
  signupAlertsPerDay: 50,    // new sign-up emails to Wes per day, counted separately
  heldRetriesPerRun: 5,      // held Meta sign-ups retried on each import
  suspiciousPerHour: 5,      // dropped attack-looking requests before emails pause
  pauseSeconds: 21600,       // 6 hours (the longest CacheService allows)
  repeatSeconds: 21600,      // the same address is ignored for 6 hours after a sign-up
  quotaReserve: 25,          // keep this many Apps Script email sends for alerts
  maxBodyChars: 6000,
  contactPerDay: 20,         // contact-form messages emailed to Wes per day
  contactRepeatSeconds: 600, // the same address can send one message per 10 minutes
  contactMaxChars: 2000,     // longest message accepted
  botFailAlertPerHour: 20    // failed bot checks in an hour before Wes gets one note
};

// One plain ASCII address: no quotes, commas, spaces, angle brackets or line breaks.
var EMAIL_PATTERN = /^[a-z0-9](?:[a-z0-9._%+-]{0,62}[a-z0-9])?@(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24}$/;
var PAGE_PREFIX = "https://squish.run/books";
var TURNSTILE_VERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify";
var TURNSTILE_HOSTS = ["squish.run", "www.squish.run"];

// Throwaway inbox services, request catchers and reserved test domains.
// Sign-ups from these are dropped silently. Add more with the
// EXTRA_BLOCKED_DOMAINS script property.
var BLOCKED_DOMAINS = [
  "example.com", "example.net", "example.org", "mailinator.com", "mailinator.net",
  "mailinator2.com", "euploading.com", "guerrillamail.com", "guerrillamail.net",
  "guerrillamail.org", "guerrillamailblock.com", "sharklasers.com", "grr.la",
  "10minutemail.com", "10minutemail.net", "yopmail.com", "yopmail.net", "yopmail.fr",
  "temp-mail.org", "tempmail.com", "tempmail.net", "tempmailo.com", "temp-mail.io",
  "trashmail.com", "trashmail.de", "getnada.com", "nada.email", "maildrop.cc",
  "dispostable.com", "throwawaymail.com", "mailnesia.com", "mohmal.com",
  "emailondeck.com", "fakeinbox.com", "mintemail.com", "spamgourmet.com",
  "mailcatch.com", "mytemp.email", "tempinbox.com", "burnermail.io", "inboxkitten.com",
  "mail.tm", "mail.gw", "moakt.com", "tmpmail.org", "tmpmail.net", "1secmail.com",
  "1secmail.org", "1secmail.net", "emailfake.com", "fakemail.net", "webhook.site",
  "postb.in", "pipedream.net", "requestbin.net", "burpcollaborator.net", "oast.fun",
  "oast.me", "oast.pro", "oast.live", "oast.site", "oast.online", "interact.sh"
];
var BLOCKED_SUFFIXES = [".example", ".test", ".invalid", ".localhost", ".local", ".internal"];

// Text with no place in a name or tag: formulas, mail headers, markup, links,
// line breaks.
var ATTACK_PATTERN = /[=<>{}\[\]\\`"\r\n\t\u0000]|https?:|\b(?:to|cc|bcc|from|subject|reply-to|content-type)\s*:|\b(?:import(?:xml|data|html|feed|range)|image|hyperlink|webservice)\s*\(/i;
var FORMULA_START = /^[=+\-@\t\r\uFF1D\uFF0B\uFF0D\uFF20]/;

function doPost(e) {
  try {
    if (getProp("PAUSED") === "true") {
      return reply({ ok: true });
    }
    var body = (e && e.postData && e.postData.contents) || "";
    if (!body || body.length > LIMITS.maxBodyChars) {
      return reply({ ok: false, error: "bad_request" });
    }
    var data;
    try {
      data = JSON.parse(body);
    } catch (parseErr) {
      return reply({ ok: false, error: "bad_request" });
    }
    if (!data || typeof data !== "object" || Array.isArray(data)) {
      return reply({ ok: false, error: "bad_request" });
    }

    // Honeypot: real people never fill the hidden "website" field.
    if (data.website) {
      return reply({ ok: true });
    }

    // Bot check (Cloudflare Turnstile). Off until TURNSTILE_SECRET is set.
    var expectedAction = asString(data.purpose) === "contact" ? "contact" : "signup";
    if (!botCheckPasses(data.cfToken, expectedAction)) {
      if (bumpHourly("botfail") === LIMITS.botFailAlertPerHour) {
        sendAlert("Squish: many failed bot checks",
          LIMITS.botFailAlertPerHour + " sign-ups or messages failed the Turnstile bot check this hour. " +
          "That is usually bots. If real people say the form won't work, check the Turnstile widget in Cloudflare " +
          "and that TURNSTILE_SECRET matches it.");
      }
      return reply({ ok: false, error: "bot_check" });
    }

    if (asString(data.purpose) === "contact") {
      return handleContact(data);
    }

    var rawName = asString(data.firstName);
    var rawSource = asString(data.src);
    var rawPage = asString(data.page);
    var rawEmail = asString(data.email).trim();

    // Attack-looking input: answer ok so a scanner learns nothing, store nothing.
    if (ATTACK_PATTERN.test(rawName) || ATTACK_PATTERN.test(rawSource) ||
        FORMULA_START.test(rawName.trim()) || FORMULA_START.test(rawSource.trim()) ||
        !pageLooksSafe(rawPage) || FORMULA_START.test(rawEmail) ||
        /[\s,;<>"()\\=]/.test(rawEmail)) {
      noteSuspicious("attack-looking input");
      return reply({ ok: true });
    }

    var email = rawEmail.toLowerCase();
    if (email.length > 254 || email.indexOf("..") !== -1 || !EMAIL_PATTERN.test(email)) {
      return reply({ ok: false, error: "invalid_email" });
    }
    if (isBlockedDomain(email)) {
      noteSuspicious("throwaway or test domain");
      return reply({ ok: true });
    }

    var firstName = cleanName(rawName);
    var source = cleanSource(rawSource);
    var page = cleanPage(rawPage);
    var consent = data.consent === true || data.consent === "true";
    var purpose = asString(data.purpose) === "printables" ? "printables" : "list";

    // The Join page requires consent. The printables form may send without it
    // (the person only asked for the coloring pages).
    if (!consent && purpose !== "printables") {
      return reply({ ok: false, error: "no_consent" });
    }

    var cache = CacheService.getScriptCache();
    var seenKey = "seen:" + hashKey(email);

    var lock = LockService.getScriptLock();
    if (!lock.tryLock(10000)) {
      return reply({ ok: false, error: "busy" });
    }
    var result, mayEmail;
    try {
      // The same address within six hours: nothing new to do.
      if (cache.get(seenKey)) {
        return reply({ ok: true, downloads: downloadsFor(purpose) });
      }
      var signups = bumpHourly("signups");
      if (signups > LIMITS.signupsPerHour * 4) {
        return reply({ ok: true }); // flood: drop without saving
      }
      if (signups > LIMITS.signupsPerHour) {
        startPause("more than " + LIMITS.signupsPerHour + " sign-ups in an hour");
      }
      cache.put(seenKey, "1", LIMITS.repeatSeconds);
      result = upsertRow(email, firstName, source, page, consent);
      mayEmail = result.sendWelcome && reserveWelcomeSlot();
      if (result.sendWelcome && !mayEmail) {
        getSheet().getRange(result.row, COL.welcome).setValue(HELD);
      }
    } finally {
      lock.releaseLock();
    }

    if (mayEmail) {
      var inSender = false;
      if (result.status === "Subscribed") {
        inSender = addToSender(email, firstName);
      }
      var sent = (inSender && senderSendsWelcome()) ? true : sendWelcome(email, firstName, result.status);
      setWelcomeCell(result.row, email, sent ? new Date() : HELD);
    }

    notifyWes(email, firstName, source, page, result, mayEmail);
    return reply({ ok: true, downloads: downloadsFor(purpose) });
  } catch (err) {
    console.error("Squish subscribe failed: " + err);
    return reply({ ok: false, error: "server_error" });
  }
}

/**
 * True when the Turnstile token is valid for squish.run, or when the bot check
 * is off (no TURNSTILE_SECRET). Fails closed if Cloudflare can't be reached.
 */
function botCheckPasses(token, expectedAction) {
  var secret = getProp("TURNSTILE_SECRET");
  if (!secret) {
    return true; // bot check not switched on yet
  }
  if (typeof token !== "string" || !token || token.length > 2048) {
    return false;
  }
  try {
    var res = UrlFetchApp.fetch(TURNSTILE_VERIFY_URL, {
      method: "post",
      payload: { secret: secret, response: token },
      muteHttpExceptions: true
    });
    var result = JSON.parse(res.getContentText() || "{}");
    if (result.success !== true) {
      console.warn("Turnstile rejected a token: " + JSON.stringify(result["error-codes"] || []));
      return false;
    }
    return TURNSTILE_HOSTS.indexOf(String(result.hostname || "")) !== -1 && result.action === expectedAction;
  } catch (err) {
    console.warn("Turnstile check failed: " + err);
    return false;
  }
}

/**
 * Contact form: checks the message and emails it to Wes. Nothing goes in the
 * sheet. Attack-looking input is dropped silently, like sign-ups.
 */
function handleContact(data) {
  var rawName = asString(data.name).trim();
  var rawEmail = asString(data.email).trim();
  var message = asString(data.message).replace(/\r\n?/g, "\n");
  message = message.replace(/[\u0000-\u0008\u000B-\u001F\u007F\u200B-\u200F\u202A-\u202E\u2060-\u2069\uFEFF]/g, "").trim();

  if (ATTACK_PATTERN.test(rawName) || FORMULA_START.test(rawName) ||
      FORMULA_START.test(rawEmail) || /[\s,;<>"()\\=]/.test(rawEmail)) {
    noteSuspicious("attack-looking contact message");
    return reply({ ok: true });
  }
  var email = rawEmail.toLowerCase();
  if (email.length > 254 || email.indexOf("..") !== -1 || !EMAIL_PATTERN.test(email)) {
    return reply({ ok: false, error: "invalid_email" });
  }
  if (!message || message.length > LIMITS.contactMaxChars) {
    return reply({ ok: false, error: "bad_message" });
  }
  if (isBlockedDomain(email)) {
    noteSuspicious("contact message from a throwaway or test domain");
    return reply({ ok: true });
  }
  var links = message.match(/https?:\/\/|www\./gi) || [];
  if (links.length > 2) {
    noteSuspicious("contact message with many links");
    return reply({ ok: true });
  }

  var name = cleanName(rawName) || "(not given)";
  var cache = CacheService.getScriptCache();
  var key = "contact:" + hashKey(email);
  var lock = LockService.getScriptLock();
  if (!lock.tryLock(10000)) {
    return reply({ ok: false, error: "busy" });
  }
  try {
    if (cache.get(key)) {
      return reply({ ok: true }); // one message per address per 10 minutes
    }
    cache.put(key, "1", LIMITS.contactRepeatSeconds);
    var count = bumpDaily("contact");
    if (count > LIMITS.contactPerDay) {
      if (count === LIMITS.contactPerDay + 1) {
        sendAlert("Squish: contact form limit reached for today",
          "More than " + LIMITS.contactPerDay + " contact messages today, so the rest are dropped until tomorrow. That's unusual; it may be spam.");
      }
      return reply({ ok: true });
    }
  } finally {
    lock.releaseLock();
  }
  if (MailApp.getRemainingDailyQuota() < 2) {
    return reply({ ok: false, error: "busy" });
  }
  MailApp.sendEmail({
    to: NOTIFY_EMAIL,
    subject: "New contact message from Learning with Squish",
    body: "Name: " + name + "\n" +
      "Email: " + email + "\n" +
      "Time: " + Utilities.formatDate(new Date(), TIME_ZONE, "EEE MMM d, yyyy h:mm a z") + "\n\n" +
      message + "\n\n" +
      "--\nSent from the contact form on squish.run/books. Reply to this email to answer them.",
    replyTo: email,
    name: "Squish contact form"
  });
  return reply({ ok: true });
}

/**
 * Adds a Squish List subscriber to the Sender group (which starts the Sender
 * welcome automation). Returns true on success. Never throws: the Google Sheet
 * stays the master copy, so a Sender failure only logs and alerts Wes.
 */
function addToSender(email, firstName) {
  var token = getProp("SENDER_TOKEN");
  if (!token || !SENDER_GROUP_ID) {
    return false; // Sender not set up yet
  }
  try {
    var res = UrlFetchApp.fetch("https://api.sender.net/v2/subscribers", {
      method: "post",
      contentType: "application/json",
      headers: { Authorization: "Bearer " + token, Accept: "application/json" },
      payload: JSON.stringify({
        email: email,
        firstname: firstName,
        groups: [SENDER_GROUP_ID],
        trigger_automation: true
      }),
      muteHttpExceptions: true
    });
    var code = res.getResponseCode();
    if (code >= 200 && code < 300) {
      return true;
    }
    console.warn("Sender add failed (" + code + ")");
  } catch (err) {
    console.warn("Sender add error: " + err);
  }
  sendAlert("Squish List: could not add a subscriber to Sender",
    "Add " + email + " to the Squish List group in Sender by hand. Check the Apps Script logs for the error.");
  return false;
}

/** Unsubscribe link target: ?u=<email>&t=<token>. Also answers health checks. */
function doGet(e) {
  var params = (e && e.parameter) || {};
  if (!params.u) {
    return reply({ ok: true });
  }
  var email = String(params.u).trim().toLowerCase();
  if (email.length > 254 || !EMAIL_PATTERN.test(email) || !safeEqual(params.t, tokenFor(email))) {
    return htmlPage("That unsubscribe link didn't work. Reply to any Squish email and Wes will remove you by hand.");
  }
  var lock = LockService.getScriptLock();
  if (!lock.tryLock(10000)) {
    return htmlPage("We're a little busy. Please open the link again in a minute.");
  }
  var changed = false;
  try {
    var sheet = getSheet();
    var row = findRow(sheet, email);
    if (row && sheet.getRange(row, COL.status).getValue() !== "Unsubscribed") {
      sheet.getRange(row, COL.status).setValue("Unsubscribed");
      changed = true;
    }
  } finally {
    lock.releaseLock();
  }
  if (changed) {
    sendAlert("Squish List unsubscribe: " + email,
      "Marked Unsubscribed in the sheet. If they are in Sender, unsubscribe them there too.");
  }
  return htmlPage("You're unsubscribed from the Squish List. Thanks for reading with Squish!");
}

function upsertRow(email, firstName, source, page, consent, consentLabel) {
  var optIn = consentLabel || "Yes (web form)";
  var sheet = getSheet();
  ensureHeaders(sheet);
  var status = consent ? "Subscribed" : "Printables only";
  var row = findRow(sheet, email);
  if (!row) {
    row = sheet.getLastRow() + 1;
    writeRow(sheet, row, [new Date(), firstName, email, source, page,
      consent ? optIn : "No (printables only)", status, ""]);
    return { row: row, isNew: true, status: status, sendWelcome: true, changed: true };
  }
  var current = String(sheet.getRange(row, COL.status).getValue() || "Subscribed");
  if (current === "Unsubscribed") {
    // Anyone can type anyone's address, so an opt-out is never undone by the
    // web form. Wes can resubscribe a real person by hand.
    return { row: row, isNew: false, status: current, sendWelcome: false, changed: false, resubAttempt: consent };
  }
  var changed = false;
  // A new opt-in upgrades a printables-only row; it never downgrades.
  if (consent && current !== "Subscribed") {
    writeCell(sheet, row, COL.consent, optIn);
    writeCell(sheet, row, COL.status, "Subscribed");
    current = "Subscribed";
    changed = true;
  }
  var welcomed = sheet.getRange(row, COL.welcome).getValue();
  return { row: row, isNew: false, status: current, sendWelcome: !welcomed || welcomed === HELD, changed: changed };
}

function sendWelcome(email, firstName, status) {
  var address = String(getProp("POSTAL_ADDRESS") || "").trim();
  if (!address) {
    limitNote("no-address", "Squish: welcome emails held (postal address not set)",
      "Add the script property POSTAL_ADDRESS (Project Settings > Script properties) so welcome emails can go out. Rows show \"" + HELD + "\" until then.");
    return false;
  }
  var links = downloadLinks();
  if (!links.story || !links.coloring) {
    limitNote("no-links", "Squish: welcome emails held (download links not set)",
      "Add the script property DOWNLOAD_LINKS with the Google Drive links of the free story and coloring pages, so welcome emails can go out. Rows show \"" + HELD + "\" until then.");
    return false;
  }
  var STORY_URL = links.story;
  var PRINTABLES_URL = links.coloring;
  var hello = firstName ? "Hi " + firstName + "," : "Hi there,";
  var subscribed = status === "Subscribed";
  var lines = [hello, ""];
  if (subscribed) {
    lines = lines.concat([
      "Thanks for joining the Squish List! Here is your free story, How Squish Met Lilyan:",
      STORY_URL,
      "",
      "And here are free Squish and Lilyan coloring pages:",
      PRINTABLES_URL,
      "",
      "I'll send a few gift emails in your first month, then about one email a week with new books, free printables and a heads-up when Squish ebooks are free on Amazon."
    ]);
  } else {
    lines = lines.concat([
      "Thanks for stopping by Learning with Squish! Here are your free Squish and Lilyan coloring pages:",
      PRINTABLES_URL,
      "",
      "That's the only email you'll get from me unless you join the Squish List (it comes with a free Squish story): " + SITE + "subscribe/"
    ]);
  }
  lines = lines.concat([
    "",
    "All the books are here: " + SITE,
    "",
    subscribed ? "Happy reading," : "Happy coloring,",
    "Wes (and Lilyan and Squish)",
    "",
    "--",
    "Learning with Squish, Konjo Publishing",
    address,
    "Didn't sign up? Ignore this email or unsubscribe: " + unsubscribeUrl(email)
  ]);
  try {
    MailApp.sendEmail({
      to: email,
      subject: subscribed ? "Your free Squish story is here" : "Your free Squish coloring pages",
      body: lines.join("\n"),
      name: SENDER_NAME,
      replyTo: NOTIFY_EMAIL
    });
    return true;
  } catch (err) {
    console.warn("Welcome email failed: " + err);
    return false;
  }
}

function notifyWes(email, firstName, source, page, result, emailed) {
  var subject;
  if (result.resubAttempt) {
    subject = "Squish sign-up from an unsubscribed address: " + email;
  } else if (result.isNew) {
    subject = "New Squish " + (result.status === "Subscribed" ? "subscriber" : "printables request") + ": " + email;
  } else if (result.changed) {
    subject = "Squish sign-up (already on sheet, now " + result.status + "): " + email;
  } else {
    return; // nothing new to report
  }
  var welcome = result.sendWelcome ? (emailed ? "sent" : "held by limits; send by hand if real") : "not needed";
  sendSignupAlert(subject,
    "Name: " + (firstName || "(not given)") + "\n" +
    "Email: " + email + "\n" +
    "Status: " + result.status + "\n" +
    "Welcome email: " + welcome + "\n" +
    "Source: " + source + "\n" +
    "Page: " + page + "\n" +
    "Time: " + Utilities.formatDate(new Date(), TIME_ZONE, "EEE MMM d, yyyy h:mm a z") + "\n\n" +
    (result.resubAttempt ? "This address unsubscribed before, and the form did not resubscribe it. If it's really them, change Status by hand.\n\n" : "") +
    "Sheet: " + SpreadsheetApp.getActiveSpreadsheet().getUrl());
}

/* ------------------------------------------------------------------ */
/* Limits, pauses and alerts                                          */
/* ------------------------------------------------------------------ */

/** Takes one welcome slot if every limit allows it. Call inside the script lock. */
function reserveWelcomeSlot() {
  if (emailsPaused()) {
    return false;
  }
  if (MailApp.getRemainingDailyQuota() <= LIMITS.quotaReserve) {
    limitNote("welcome-quota", "Squish: welcome emails held (Apps Script email quota low)",
      "Fewer than " + LIMITS.quotaReserve + " Apps Script email sends are left today, so new welcome emails are held. Rows show \"" + HELD + "\".");
    return false;
  }
  if (readHourly("welcome") >= LIMITS.welcomePerHour) {
    limitNote("welcome-hour", "Squish: welcome emails held (hourly limit)",
      LIMITS.welcomePerHour + " welcome emails went out in the last hour, so new ones are held for now. That's unusual, so check the sheet for fake sign-ups.");
    return false;
  }
  if (readDaily("welcome") >= LIMITS.welcomePerDay) {
    limitNote("welcome-day", "Squish: welcome emails held (daily limit)",
      LIMITS.welcomePerDay + " welcome emails went out today, so new ones are held until tomorrow. Rows show \"" + HELD + "\".");
    return false;
  }
  bumpHourly("welcome");
  bumpDaily("welcome");
  return true;
}

/** Emails Wes about a problem, unless today's problem-alert limit is used up. */
function sendAlert(subject, body) {
  mailWes("alerts", LIMITS.alertsPerDay, 2, subject, body, "problem alerts");
}

/**
 * Emails Wes about a new sign-up. Counted apart from problem alerts, so a good
 * day for sign-ups can't hide a real problem. Stops early enough to leave the
 * email sends that welcome emails need (LIMITS.quotaReserve).
 */
function sendSignupAlert(subject, body) {
  mailWes("signupAlerts", LIMITS.signupAlertsPerDay, LIMITS.quotaReserve + 5, subject, body, "sign-up emails");
}

function mailWes(counter, limit, minQuota, subject, body, label) {
  var count = bumpDaily(counter);
  if (count > limit + 1 || MailApp.getRemainingDailyQuota() < minQuota) {
    return;
  }
  if (count === limit + 1) {
    subject = "Squish: no more " + label + " today";
    body = "You've had " + limit + " Squish " + label + " today, so the rest are skipped until tomorrow. " +
      "New sign-ups are still saved in the sheet.";
  }
  MailApp.sendEmail({ to: NOTIFY_EMAIL, subject: String(subject).replace(/[\r\n]+/g, " ").slice(0, 200), body: body });
}

/** One note per kind per hour, so a flood can't flood Wes either. */
function limitNote(kind, subject, body) {
  var cache = CacheService.getScriptCache();
  if (cache.get("note:" + kind)) {
    return;
  }
  cache.put("note:" + kind, "1", 3600);
  sendAlert(subject, body);
}

function noteSuspicious(reason) {
  console.warn("Dropped a sign-up: " + reason);
  var lock = LockService.getScriptLock();
  if (!lock.tryLock(5000)) {
    return;
  }
  try {
    if (bumpHourly("suspicious") >= LIMITS.suspiciousPerHour) {
      startPause(LIMITS.suspiciousPerHour + " or more fake or attack-looking sign-ups in an hour");
    }
  } finally {
    lock.releaseLock();
  }
}

function startPause(reason) {
  var cache = CacheService.getScriptCache();
  if (cache.get("pause")) {
    return;
  }
  cache.put("pause", reason, LIMITS.pauseSeconds);
  sendAlert("Squish sign-ups: emails paused for 6 hours",
    "Reason: " + reason + ".\n\nWelcome emails and Sender adds are paused for 6 hours. Real sign-ups are still saved, marked \"" + HELD + "\".\n" +
    "To stop everything, add the script property PAUSED = true. To resume early, run clearPause() in the Apps Script editor.");
}

function emailsPaused() {
  return !!CacheService.getScriptCache().get("pause");
}

/** Run from the editor to end an automatic pause early. */
function clearPause() {
  CacheService.getScriptCache().remove("pause");
  console.log("Pause cleared.");
}

function hourKey(name) {
  return "h:" + name + ":" + Utilities.formatDate(new Date(), "UTC", "yyyyMMddHH");
}

function readHourly(name) {
  return Number(CacheService.getScriptCache().get(hourKey(name)) || 0);
}

function bumpHourly(name) {
  var cache = CacheService.getScriptCache();
  var key = hourKey(name);
  var n = Number(cache.get(key) || 0) + 1;
  cache.put(key, String(n), 3700);
  return n;
}

function dayPrefix() {
  return "d:" + Utilities.formatDate(new Date(), TIME_ZONE, "yyyy-MM-dd") + ":";
}

function readDaily(name) {
  return Number(PropertiesService.getScriptProperties().getProperty(dayPrefix() + name) || 0);
}

function bumpDaily(name) {
  var props = PropertiesService.getScriptProperties();
  var today = dayPrefix();
  var keys = props.getKeys();
  for (var i = 0; i < keys.length; i++) {
    if (keys[i].indexOf("d:") === 0 && keys[i].indexOf(today) !== 0) {
      props.deleteProperty(keys[i]); // yesterday's counters
    }
  }
  var n = Number(props.getProperty(today + name) || 0) + 1;
  props.setProperty(today + name, String(n));
  return n;
}

/* ------------------------------------------------------------------ */
/* Input cleaning                                                     */
/* ------------------------------------------------------------------ */

function asString(value) {
  return (typeof value === "string" || typeof value === "number") ? String(value) : "";
}

/** Letters (any language), spaces, hyphens and apostrophes; 40 characters. */
function cleanName(raw) {
  var s = String(raw || "").normalize("NFKC");
  s = s.replace(/[\u0000-\u001F\u007F-\u009F\u200B-\u200F\u202A-\u202E\u2060-\u2069\uFEFF]/g, " ");
  s = s.replace(/[^\p{L}\p{M} '\u2019-]/gu, "").replace(/\s+/g, " ").trim();
  s = s.replace(/^['\u2019-]+/, "").trim();
  return s.slice(0, 40);
}

/** Short tag like "subscribe-page|a" or "books-prompt|pin-12". */
function cleanSource(raw) {
  var s = String(raw || "").toLowerCase().replace(/[^a-z0-9_|.-]/g, "").replace(/^[^a-z0-9]+/, "").slice(0, 60);
  return s || "(none)";
}

/** A page value from the site is a plain URL; formulas and markup are not. */
function pageLooksSafe(raw) {
  var s = String(raw || "").trim();
  return !FORMULA_START.test(s) && !/[\s"'<>\\`{}^]/.test(s);
}

/** Only squish.run/books addresses are kept; anything else is "(other)". */
function cleanPage(raw) {
  var s = String(raw || "").trim();
  if (!s) {
    return "(none)";
  }
  if (s.indexOf(PAGE_PREFIX) !== 0) {
    return "(other)";
  }
  var next = s.charAt(PAGE_PREFIX.length);
  if (next && "/?#".indexOf(next) === -1) {
    return "(other)"; // e.g. https://squish.run/books.evil.example
  }
  return s.replace(/[^A-Za-z0-9\-._~:\/?#&=%+]/g, "").slice(0, 200);
}

function isBlockedDomain(email) {
  var domain = email.slice(email.lastIndexOf("@") + 1);
  var extra = String(getProp("EXTRA_BLOCKED_DOMAINS") || "").toLowerCase().split(",")
    .map(function (d) { return d.trim(); }).filter(String);
  var list = BLOCKED_DOMAINS.concat(extra);
  for (var i = 0; i < list.length; i++) {
    if (domain === list[i] || endsWith(domain, "." + list[i])) {
      return true;
    }
  }
  for (var j = 0; j < BLOCKED_SUFFIXES.length; j++) {
    if (endsWith(domain, BLOCKED_SUFFIXES[j])) {
      return true;
    }
  }
  return false;
}

function endsWith(s, suffix) {
  return s.length >= suffix.length && s.slice(s.length - suffix.length) === suffix;
}

/** Stores text as plain text: a leading = + - @ tab or CR gets an apostrophe. */
function asText(value) {
  if (typeof value === "string" && FORMULA_START.test(value)) {
    return "'" + value;
  }
  return value;
}

function writeRow(sheet, row, values) {
  sheet.getRange(row, 1, 1, values.length).setValues([values.map(asText)]);
}

function writeCell(sheet, row, col, value) {
  sheet.getRange(row, col).setValue(asText(value));
}

function setWelcomeCell(row, email, value) {
  var lock = LockService.getScriptLock();
  if (!lock.tryLock(10000)) {
    return;
  }
  try {
    var sheet = getSheet();
    // Rows can shift if Wes deletes rows meanwhile, so check the address first.
    var same = String(sheet.getRange(row, COL.email).getDisplayValue()).trim().toLowerCase() === email;
    var target = same ? row : findRow(sheet, email);
    if (target) {
      sheet.getRange(target, COL.welcome).setValue(value);
    }
  } finally {
    lock.releaseLock();
  }
}

function hashKey(text) {
  return Utilities.base64EncodeWebSafe(Utilities.computeDigest(Utilities.DigestAlgorithm.SHA_256, text)).slice(0, 32);
}

function safeEqual(a, b) {
  a = String(a || "");
  b = String(b || "");
  if (a.length !== b.length) {
    return false;
  }
  var diff = 0;
  for (var i = 0; i < a.length; i++) {
    diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  }
  return diff === 0;
}

/**
 * The Drive share links of the free PDFs, from the DOWNLOAD_LINKS property.
 * Only https://drive.google.com/ and https://docs.google.com/ links are kept,
 * so a typo can't put a strange link in front of subscribers.
 */
function downloadLinks() {
  var raw = getProp("DOWNLOAD_LINKS");
  if (!raw) { return {}; }
  var parsed;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    console.warn("DOWNLOAD_LINKS is not valid JSON: " + err);
    return {};
  }
  var out = {};
  DOWNLOAD_KEYS.forEach(function (key) {
    var url = parsed && typeof parsed[key] === "string" ? parsed[key].trim() : "";
    if (/^https:\/\/(drive|docs)\.google\.com\/[^\s"'<>]+$/.test(url)) {
      out[key] = url;
    } else if (url) {
      console.warn("DOWNLOAD_LINKS." + key + " is not a Google Drive link; skipped");
    }
  });
  return out;
}

/** The links a successful request may see: all of them for the Squish List, the coloring pages for printables. */
function downloadsFor(purpose) {
  var links = downloadLinks();
  var keys = purpose === "printables" ? PRINTABLES_KEYS : DOWNLOAD_KEYS;
  var out = {};
  keys.forEach(function (key) { if (links[key]) { out[key] = links[key]; } });
  return out;
}

// ---------------------------------------------------------------- Meta lead ads

var META_API = "https://graph.facebook.com/v25.0/";
var META_OVERLAP_SECONDS = 120; // re-read the last 2 minutes; upsertRow skips repeats

/** Time-driven: imports new Meta lead form sign-ups into the sheet and Sender. */
function importMetaLeads() {
  if (getProp("PAUSED") === "true") {
    return;
  }
  var leads = fetchMetaLeads();
  if (!leads) {
    return;
  }
  var props = PropertiesService.getScriptProperties();
  var since = Number(props.getProperty("META_LEADS_SINCE") || 0);
  var newest = since;
  var added = [];
  leads.forEach(function (lead) {
    var t = metaTime(lead.created_time);
    if (t > newest) {
      newest = t;
    }
    var person = handleMetaLead(lead);
    if (person) {
      added.push(person);
    }
  });
  props.setProperty("META_LEADS_SINCE", String(newest));
  if (added.length > 0) {
    sendSignupAlert(metaAlertSubject(added), metaAlertBody(added));
  }
  retryHeldMetaLeads();
}

/**
 * Meta sign-ups held by a limit are not returned by Meta again, so pick them
 * up from the sheet once there is room. Web sign-ups are left for Wes, because
 * a hold there can mean an attack. Each address is tried at most once in six hours.
 */
function retryHeldMetaLeads() {
  if (emailsPaused()) {
    return;
  }
  var sheet = getSheet();
  var last = sheet.getLastRow();
  if (last < 2) {
    return;
  }
  var cache = CacheService.getScriptCache();
  var rows = sheet.getRange(2, 1, last - 1, HEADERS.length).getDisplayValues();
  var tried = 0;
  for (var i = 0; i < rows.length && tried < LIMITS.heldRetriesPerRun; i++) {
    var email = String(rows[i][COL.email - 1]).trim().toLowerCase();
    if (rows[i][3] !== "meta" || rows[i][COL.status - 1] !== "Subscribed" || rows[i][COL.welcome - 1] !== HELD) {
      continue;
    }
    var key = "retry:" + hashKey(email);
    if (cache.get(key)) {
      continue;
    }
    var lock = LockService.getScriptLock();
    if (!lock.tryLock(10000)) {
      return;
    }
    var room;
    try {
      room = reserveWelcomeSlot();
    } finally {
      lock.releaseLock();
    }
    if (!room) {
      return; // still at the limit; the next run tries again
    }
    cache.put(key, "1", LIMITS.repeatSeconds);
    tried++;
    var firstName = String(rows[i][1]).trim();
    var sent = (addToSender(email, firstName) && senderSendsWelcome()) ? true : sendWelcome(email, firstName, "Subscribed");
    setWelcomeCell(i + 2, email, sent ? new Date() : HELD);
  }
}

function metaAlertSubject(people) {
  return "Squish List: " + people.length + " new sign-up" + (people.length === 1 ? "" : "s") + " from Meta";
}

/** One line per person: name and email. */
function metaAlertBody(people) {
  return people.map(function (p) {
    return "Name: " + (p.firstName || "(not given)") + "\nEmail: " + p.email;
  }).join("\n\n") +
    "\n\nAdded to the Squish Subscribers sheet (source \"meta\") and sent to Sender.\n" +
    "Time: " + Utilities.formatDate(new Date(), TIME_ZONE, "EEE MMM d, yyyy h:mm a z") + "\n" +
    "Sheet: " + SpreadsheetApp.getActiveSpreadsheet().getUrl();
}

/**
 * Run once from the editor: emails a preview of the Meta sign-up alert,
 * built from the newest "meta" row on the sheet, to the address in
 * TEST_ALERT_EMAIL (default wes@squish.run). Changes nothing.
 */
function testMetaAlert() {
  var to = getProp("TEST_ALERT_EMAIL") || "wes@squish.run";
  var sheet = getSheet();
  var last = sheet.getLastRow();
  var person = null;
  if (last >= 2) {
    var rows = sheet.getRange(2, 1, last - 1, 4).getDisplayValues();
    for (var i = rows.length - 1; i >= 0 && !person; i--) {
      if (String(rows[i][3]).trim() === "meta") {
        person = { firstName: rows[i][1], email: rows[i][2] };
      }
    }
  }
  if (!person) {
    console.log("No meta rows on the sheet yet; nothing to preview.");
    return;
  }
  MailApp.sendEmail({ to: to, subject: "[TEST] " + metaAlertSubject([person]), body: metaAlertBody([person]) });
  console.log("Sent a test Meta alert to " + to);
}

/** Run once from the editor: shows how many leads Meta returns, saves nothing. */
function testMetaLeads() {
  var leads = fetchMetaLeads();
  console.log(leads ? "Meta returned " + leads.length + " lead(s) since the last import." :
    "Meta lead import is not working yet. See the log above.");
}

/** Run once from the editor: runs importMetaLeads() every 5 minutes. */
function installMetaLeadsTrigger() {
  ScriptApp.getProjectTriggers().forEach(function (t) {
    if (t.getHandlerFunction() === "importMetaLeads") {
      ScriptApp.deleteTrigger(t);
    }
  });
  ScriptApp.newTrigger("importMetaLeads").timeBased().everyMinutes(5).create();
  console.log("importMetaLeads will run every 5 minutes.");
}

/**
 * What we ask Meta for, richest first. If Meta refuses a set (the token may
 * lack a permission), the import tries the next one, so sign-ups still reach
 * the list with whatever Meta allows.
 */
var META_FIELD_TIERS = [
  "created_time,field_data,id,ad_id,ad_name,adset_id,adset_name,campaign_id,campaign_name,form_id,platform,is_organic",
  "created_time,field_data,ad_name,adset_name",
  "created_time,field_data"
];

/** Returns the leads created since META_LEADS_SINCE (minus a small overlap), or null. */
function fetchMetaLeads() {
  var token = getProp("META_PAGE_TOKEN");
  var formId = getProp("META_FORM_ID");
  if (!token || !formId || !/^\d+$/.test(formId)) {
    console.warn("Meta lead import is not set up: add META_PAGE_TOKEN and META_FORM_ID.");
    return null;
  }
  var since = Number(getProp("META_LEADS_SINCE") || 0);
  return fetchMetaLeadsFrom(formId, Math.max(0, since - META_OVERLAP_SECONDS), token);
}

/** Reads one form's leads created after a Unix time. Returns an array, or null on failure. */
function fetchMetaLeadsFrom(formId, after, token) {
  var tier = 0;
  var buildUrl = function (fields) {
    return META_API + formId + "/leads?fields=" + fields + "&limit=100" +
      "&filtering=" + encodeURIComponent(JSON.stringify([
        { field: "time_created", operator: "GREATER_THAN", value: after }])) +
      "&access_token=" + encodeURIComponent(token);
  };
  var url = buildUrl(META_FIELD_TIERS[tier]);
  var all = [];
  for (var page = 0; url && page < 20; page++) {
    var res;
    try {
      res = UrlFetchApp.fetch(url, { muteHttpExceptions: true });
    } catch (err) {
      console.warn("Meta lead fetch error: " + err);
      return null;
    }
    var code = res.getResponseCode();
    if (code !== 200 && page === 0 && tier < META_FIELD_TIERS.length - 1) {
      tier++;
      console.warn("Meta refused some lead details (HTTP " + code + "); trying a shorter list (" + tier + ")");
      url = buildUrl(META_FIELD_TIERS[tier]);
      page = -1;
      continue;
    }
    if (code !== 200) {
      var detail = "";
      try {
        var e = JSON.parse(res.getContentText()).error || {};
        detail = " (Meta error " + e.code + (e.error_subcode ? "/" + e.error_subcode : "") + ")";
      } catch (ignored) {
        console.warn("Meta error body was not JSON");
      }
      console.warn("Meta lead fetch failed: HTTP " + code + detail);
      if (bumpDaily("metaFail") === 1) {
        sendAlert("Squish List: Meta lead import failed",
          "Meta answered HTTP " + code + detail + ". New Meta sign-ups are waiting in Meta and are not reaching the " +
          "Squish List. Usually the META_PAGE_TOKEN expired or lost the leads_retrieval permission. " +
          "Make a new Page token and replace it in Script properties, then run testMetaLeads().");
      }
      return null;
    }
    var body = JSON.parse(res.getContentText());
    all = all.concat(body.data || []);
    url = body.paging && body.paging.next ? body.paging.next : null;
  }
  return all;
}

/** The sheet values for "Ad set" through "Form ID", in column order, all as short plain text. */
function metaLeadDetails(lead) {
  var t = metaTime(lead.created_time);
  var when = t ? Utilities.formatDate(new Date(t * 1000), Session.getScriptTimeZone(), "yyyy-MM-dd HH:mm:ss") : "";
  var organic = lead.is_organic === true ? "yes" : (lead.is_organic === false ? "no" : "");
  return [lead.adset_name, lead.ad_name, lead.campaign_name, lead.platform, organic, when,
    lead.id, lead.ad_id, lead.adset_id, lead.campaign_id, lead.form_id].map(cleanAdLabel);
}

/** Writes the Meta details for one row. IDs are long numbers, so the cells are set to plain text first. */
function writeMetaDetails(sheet, row, lead) {
  var range = sheet.getRange(row, COL.adset, 1, META_DETAIL_COUNT);
  range.setNumberFormat("@");
  range.setValues([metaLeadDetails(lead).map(asText)]);
}

/** The cleaned email address from a lead's form answers, or "". */
function metaLeadEmail(lead) {
  var email = "";
  (lead.field_data || []).forEach(function (f) {
    if (String(f.name || "").toLowerCase() === "email") {
      email = asString((f.values || [])[0]).trim().toLowerCase();
    }
  });
  return email;
}

/**
 * Run once from the editor: fills the Meta detail columns for sign-ups that
 * are already on the sheet. It reads every lead from the current form and
 * from META_OLD_FORM_IDS (a script property, form IDs separated by commas),
 * matches them to rows by email, and writes only rows whose "Lead ID" cell is
 * empty. It sends no email and adds no rows. A person who filled in more than
 * one form gets the details of their first sign-up.
 */
function backfillMetaLeadDetails() {
  var token = getProp("META_PAGE_TOKEN");
  var ids = [getProp("META_FORM_ID")].concat(String(getProp("META_OLD_FORM_IDS") || "").split(","))
    .map(function (id) { return String(id || "").trim(); })
    .filter(function (id) { return /^\d+$/.test(id); });
  if (!token || !ids.length) {
    console.warn("Backfill needs META_PAGE_TOKEN and META_FORM_ID.");
    return;
  }
  var first = {};
  var read = 0;
  for (var i = 0; i < ids.length; i++) {
    var leads = fetchMetaLeadsFrom(ids[i], 0, token);
    if (!leads) {
      console.warn("Could not read form " + ids[i] + "; nothing was changed.");
      return;
    }
    read += leads.length;
    leads.forEach(function (lead) {
      var email = metaLeadEmail(lead);
      if (email && (!first[email] || metaTime(lead.created_time) < metaTime(first[email].created_time))) {
        first[email] = lead;
      }
    });
  }
  var lock = LockService.getScriptLock();
  if (!lock.tryLock(20000)) {
    console.warn("Sheet is busy; run the backfill again in a minute.");
    return;
  }
  var filled = 0;
  try {
    var sheet = getSheet();
    ensureHeaders(sheet);
    var last = sheet.getLastRow();
    if (last >= 2) {
      var rows = sheet.getRange(2, 1, last - 1, HEADERS.length).getDisplayValues();
      for (var r = 0; r < rows.length; r++) {
        var rowEmail = String(rows[r][COL.email - 1]).trim().toLowerCase();
        if (rows[r][3] === "meta" && !rows[r][COL.leadId - 1] && first[rowEmail]) {
          writeMetaDetails(sheet, r + 2, first[rowEmail]);
          filled++;
        }
      }
    }
  } finally {
    lock.releaseLock();
  }
  console.log("Backfill: read " + read + " lead(s) from " + ids.length + " form(s); filled " + filled + " row(s).");
}

/** Adds one Meta lead like a web sign-up with consent. Returns {email, firstName} if it was new, else null. */
function handleMetaLead(lead) {
  var fields = {};
  (lead.field_data || []).forEach(function (f) {
    fields[String(f.name || "").toLowerCase()] = asString((f.values || [])[0]);
  });
  var rawEmail = (fields.email || "").trim();
  var rawName = fields.first_name || fields.full_name || "";
  if (FORMULA_START.test(rawEmail) || /[\s,;<>"()\\=]/.test(rawEmail)) {
    noteSuspicious("attack-looking Meta lead");
    return null;
  }
  var email = rawEmail.toLowerCase();
  if (!email || email.length > 254 || email.indexOf("..") !== -1 || !EMAIL_PATTERN.test(email)) {
    console.warn("Skipped a Meta lead with no valid email");
    return null;
  }
  if (isBlockedDomain(email)) {
    noteSuspicious("throwaway or test domain (Meta lead)");
    return null;
  }
  var firstName = (ATTACK_PATTERN.test(rawName) || FORMULA_START.test(rawName.trim())) ? "" :
    cleanName(rawName.split(/\s+/)[0]);

  var lock = LockService.getScriptLock();
  if (!lock.tryLock(10000)) {
    console.warn("Meta lead import busy; the lead is re-read on the next run");
    return null;
  }
  var result, mayEmail;
  try {
    result = upsertRow(email, firstName, "meta", "meta-lead-form", true, "Yes (Meta lead form)");
    if (result.isNew) {
      writeMetaDetails(getSheet(), result.row, lead);
    }
    mayEmail = result.sendWelcome && reserveWelcomeSlot();
    if (result.sendWelcome && !mayEmail) {
      getSheet().getRange(result.row, COL.welcome).setValue(HELD);
    }
  } finally {
    lock.releaseLock();
  }
  if (mayEmail) {
    var inSender = result.status === "Subscribed" && addToSender(email, firstName);
    var sent = (inSender && senderSendsWelcome()) ? true : sendWelcome(email, firstName, result.status);
    setWelcomeCell(result.row, email, sent ? new Date() : HELD);
  }
  return result.isNew ? { email: email, firstName: firstName } : null;
}

/** Ad and ad set names are typed by Wes in Ads Manager; keep them short plain text. */
function cleanAdLabel(raw) {
  return asString(raw).replace(/[\u0000-\u001F\u007F]/g, " ").trim().slice(0, 120);
}

/** Meta times look like 2026-12-25T08:49:14+0000; returns Unix seconds. */
function metaTime(text) {
  var iso = String(text || "").replace(/([+-]\d\d)(\d\d)$/, "$1:$2");
  var ms = new Date(iso).getTime();
  return isNaN(ms) ? 0 : Math.floor(ms / 1000);
}

/** True when the SENDER_SENDS_WELCOME script property is "true" (see the header). */
function senderSendsWelcome() {
  return String(getProp("SENDER_SENDS_WELCOME") || "").trim().toLowerCase() === "true";
}

function getProp(name) {
  return PropertiesService.getScriptProperties().getProperty(name);
}

/* ------------------------------------------------------------------ */
/* Sheet helpers and unsubscribe links                                */
/* ------------------------------------------------------------------ */

/** Unsubscribe link for an address; use it in every monthly email you send. */
function unsubscribeUrl(email) {
  return ScriptApp.getService().getUrl() + "?u=" + encodeURIComponent(email) + "&t=" + tokenFor(email);
}

function tokenFor(email) {
  var props = PropertiesService.getScriptProperties();
  var secret = props.getProperty("UNSUB_SECRET");
  if (!secret) {
    secret = Utilities.getUuid() + Utilities.getUuid();
    props.setProperty("UNSUB_SECRET", secret);
  }
  var bytes = Utilities.computeHmacSha256Signature(email, secret);
  return Utilities.base64EncodeWebSafe(bytes).slice(0, 22);
}

function getSheet() {
  var ss = SpreadsheetApp.getActiveSpreadsheet();
  return SHEET_NAME ? ss.getSheetByName(SHEET_NAME) : ss.getSheets()[0];
}

function ensureHeaders(sheet) {
  var width = HEADERS.length;
  var first = sheet.getRange(1, 1, 1, width).getValues()[0];
  for (var i = 0; i < width; i++) {
    if (!first[i]) {
      sheet.getRange(1, i + 1).setValue(HEADERS[i]);
    }
  }
}

function findRow(sheet, email) {
  var last = sheet.getLastRow();
  if (last < 2) {
    return 0;
  }
  var emails = sheet.getRange(2, COL.email, last - 1, 1).getDisplayValues();
  for (var i = 0; i < emails.length; i++) {
    if (String(emails[i][0]).trim().toLowerCase() === email) {
      return i + 2;
    }
  }
  return 0;
}

/** Run once from the editor to approve permissions and add the new columns. */
function testSetup() {
  ensureHeaders(getSheet());
  console.log("Quota left today: " + MailApp.getRemainingDailyQuota());
  console.log("Emails paused: " + emailsPaused());
  console.log("Postal address set: " + (getProp("POSTAL_ADDRESS") ? "yes" : "NO - add the POSTAL_ADDRESS script property, or welcome emails stay held"));
  var links = downloadLinks();
  console.log("Download links set: " + DOWNLOAD_KEYS.map(function (k) { return k + (links[k] ? " yes" : " NO"); }).join(", "));
  console.log("Bot check (Turnstile): " + (getProp("TURNSTILE_SECRET") ? "on" : "off (no TURNSTILE_SECRET)"));
  console.log("Example unsubscribe link: " + unsubscribeUrl(NOTIFY_EMAIL));
}

/**
 * Read-only check. Logs every row that holds a formula, mail-header text, a
 * bad email, a blocked domain or probe text, so you can delete those rows by
 * hand. Changes nothing.
 */
function findSuspiciousRows() {
  var sheet = getSheet();
  var last = sheet.getLastRow();
  if (last < 2) {
    console.log("No rows.");
    return;
  }
  var range = sheet.getRange(2, 1, last - 1, HEADERS.length);
  var formulas = range.getFormulas();
  var values = range.getDisplayValues();
  var found = 0;
  for (var i = 0; i < values.length; i++) {
    var reasons = [];
    if (formulas[i].some(function (f) { return !!f; })) {
      reasons.push("formula");
    }
    var text = values[i].join(" ");
    if (/[\r\n]|\b(?:to|cc|bcc)\s*:/i.test(text)) {
      reasons.push("header text");
    }
    var email = String(values[i][COL.email - 1]).trim().toLowerCase();
    if (!EMAIL_PATTERN.test(email)) {
      reasons.push("bad email");
    } else if (isBlockedDomain(email)) {
      reasons.push("throwaway or test domain");
    }
    if (/probe/i.test(text)) {
      reasons.push("probe text");
    }
    if (reasons.length) {
      found++;
      console.log("Row " + (i + 2) + " (" + reasons.join(", ") + "): " + (formulas[i][COL.email - 1] ? "(formula in email cell)" : email));
    }
  }
  console.log(found ? found + " suspicious row(s). Delete them by hand, bottom row first (right-click the row number > Delete row)." : "No suspicious rows.");
}

function reply(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}

function htmlPage(message) {
  return HtmlService.createHtmlOutput(
    '<div style="font-family:sans-serif;max-width:420px;margin:60px auto;text-align:center;color:#39205C">' +
    "<h2>Learning with Squish</h2><p>" + message + "</p>" +
    '<p><a href="' + SITE + '">Back to the books</a></p></div>'
  ).setTitle("Squish List");
}
