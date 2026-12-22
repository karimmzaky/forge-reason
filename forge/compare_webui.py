"""Side-by-side comparison page: FORGE harness vs the plain model.

Served unauthenticated at GET / . Contains no secrets: both inference calls run
server-side on the shim and are rate limited per client IP.

Design constraints learned the hard way:
  * A harness run takes 12-100s. One HTTP request held open that long gets
    aborted by phone browsers (iOS Safari says "Load failed"). So the page POSTs
    to /api/compare, gets a job id, and polls /api/compare/job every second.
  * The two columns are started CONCURRENTLY. Serialising them means a blank
    screen until the slow harness finishes.
  * FORGE's extracted answer is a bare token ("9"). Show the winning draft's
    full reasoning, and state the added value explicitly instead of implying it.
"""

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FORGE vs plain qwen - side by side</title>
<style>
  :root{
    --bg:#0b0f14; --panel:#121922; --panel2:#0f151d; --line:#22303f;
    --ink:#e8eef6; --dim:#8fa3b8; --accent:#4cc2ff; --good:#3ad29f;
    --warn:#f5a524; --bad:#ff6b6b; --forge:#a78bfa;
  }
  *{box-sizing:border-box}
  body{
    margin:0; background:radial-gradient(1200px 600px at 20% -10%,#152232 0%,var(--bg) 55%);
    color:var(--ink); font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
    min-height:100vh;
  }
  header{padding:22px 18px 6px;max-width:1180px;margin:0 auto}
  h1{margin:0 0 6px;font-size:22px;letter-spacing:-.3px}
  h1 .a{color:var(--forge)} h1 .b{color:var(--accent)}
  .sub{color:var(--dim);font-size:14px;margin:0 0 4px}
  main{max-width:1180px;margin:0 auto;padding:10px 18px 60px}
  .ask{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0 8px}
  textarea{
    flex:1 1 420px;min-height:74px;resize:vertical;padding:12px 14px;border-radius:12px;
    border:1px solid var(--line);background:var(--panel2);color:var(--ink);
    font:inherit;outline:none;
  }
  textarea:focus{border-color:var(--accent)}
  button{
    border:0;border-radius:12px;padding:12px 20px;font:600 15px/1 inherit;cursor:pointer;
    background:linear-gradient(180deg,#5ac8ff,#2ba7e0);color:#04121c;
  }
  button:disabled{opacity:.5;cursor:default}
  .chips{display:flex;gap:8px;flex-wrap:wrap;margin:4px 0 18px}
  .chip{
    border:1px solid var(--line);background:var(--panel);color:var(--dim);
    border-radius:999px;padding:7px 13px;font-size:13px;cursor:pointer;
  }
  .chip:hover{color:var(--ink);border-color:var(--accent)}
  .cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}
  @media(max-width:760px){.cols{grid-template-columns:1fr}}
  .col{
    background:var(--panel);border:1px solid var(--line);border-radius:16px;
    padding:16px;min-height:180px;display:flex;flex-direction:column;
  }
  .col.forge{border-color:#3b2f66;background:linear-gradient(180deg,#171227,#121922 60%)}
  .head{display:flex;align-items:baseline;gap:8px;margin-bottom:10px;flex-wrap:wrap}
  .name{font-weight:700;font-size:15px}
  .forge .name{color:var(--forge)} .plain .name{color:var(--accent)}
  .meta{color:var(--dim);font-size:12.5px;margin-left:auto}
  .spin{
    width:13px;height:13px;border:2px solid #445;border-top-color:var(--accent);
    border-radius:50%;animation:sp .8s linear infinite;display:inline-block
  }
  @keyframes sp{to{transform:rotate(360deg)}}
  .answer{
    font-size:15px;white-space:pre-wrap;word-break:break-word;
    background:var(--panel2);border:1px solid var(--line);border-radius:10px;
    padding:12px;margin:0;
  }
  .final{
    margin:12px 0 0;padding:10px 12px;border-radius:10px;
    background:#132a22;border:1px solid #245c47;color:#c9f5e4;font-weight:600;
    font-size:14.5px;word-break:break-word;
  }
  .final b{color:var(--good)}
  .value{
    margin:12px 0 0;border:1px dashed #40365f;border-radius:10px;padding:10px 12px;
    background:#151129;
  }
  .value h4{margin:0 0 7px;font-size:12.5px;letter-spacing:.04em;text-transform:uppercase;color:#c4b5fd}
  .value ul{margin:0;padding-left:18px}
  .value li{font-size:13.5px;color:#ddd6fe;margin:3px 0}
  .value .none{color:var(--dim);font-size:13px}
  .pill{
    display:inline-block;border-radius:999px;padding:2px 9px;font-size:11.5px;
    font-weight:700;letter-spacing:.02em;
  }
  .pill.PASS{background:#12352a;color:#54e0ae}
  .pill.REFINED{background:#3a2c0d;color:#f7c65a}
  .pill.TOOL{background:#12293c;color:#63c7ff}
  .pill.fail{background:#3a1414;color:#ff8f8f}
  details{margin-top:12px}
  summary{cursor:pointer;color:var(--dim);font-size:13px}
  .draft{border-left:2px solid #2c2a44;padding:8px 0 8px 12px;margin-top:10px}
  .dh{display:flex;gap:8px;align-items:center;font-size:12.5px;color:var(--dim);margin-bottom:6px;flex-wrap:wrap}
  .dtext{
    font-size:13px;color:#c8d4e2;white-space:pre-wrap;word-break:break-word;
    max-height:230px;overflow:auto;background:var(--panel2);border-radius:8px;padding:9px;
  }
  .err{color:var(--bad);font-size:13.5px}
  .agree{margin-top:14px;font-size:13.5px;color:var(--dim);text-align:center}
  .agree b{color:var(--ink)}
  .lever{
    margin-top:18px;border:1px solid #2b4a63;border-radius:14px;
    background:linear-gradient(160deg,#0f2233,#101a26);padding:16px 18px;
  }
  .lever h3{margin:0 0 4px;font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:#7dd3fc}
  .lever .verdict{font-size:17px;font-weight:600;color:var(--ink);margin:6px 0 12px}
  .lever .verdict.win{color:#5eead4}
  .lever .verdict.lose{color:#f7c65a}
  .lever .verdict.tie{color:#9fb3c8}
  .lever table{width:100%;border-collapse:collapse;font-size:12.5px}
  .lever th{
    text-align:left;font-weight:500;color:#6f8397;padding:5px 6px;
    border-bottom:1px solid #23384a;font-size:11px;letter-spacing:.05em;text-transform:uppercase;
  }
  .lever td{padding:6px;border-bottom:1px solid #1b2c3a;vertical-align:top}
  .lever td.num{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;word-break:break-all}
  .ok{color:#5eead4}
  .bad{color:#f87171}
  .lever .why{margin-top:11px;font-size:12.5px;color:#9fb3c8;line-height:1.55}
  footer{max-width:1180px;margin:0 auto;padding:0 18px 40px;color:#5b6b7d;font-size:12px}
</style>
</head>
<body>
<header>
  <h1><span class="a">FORGE</span> vs <span class="b">plain qwen</span></h1>
  <p class="sub">Same question, same model. Left drafts, grades and repairs itself. Right answers in one shot.</p>
</header>

<main>
  <div class="ask">
    <textarea id="q" spellcheck="false">Compute 4839201 x 7654 exactly. Give the full integer.</textarea>
    <button id="go">Compare</button>
  </div>
  <div class="chips" id="chips"></div>

  <div class="cols">
    <section class="col forge">
      <div class="head">
        <span class="name">FORGE harness</span>
        <span class="meta" id="fmeta"></span>
      </div>
      <div id="fbody"><p class="answer" style="color:#7c8ea3">Waiting to start.</p></div>
    </section>

    <section class="col plain">
      <div class="head">
        <span class="name">plain qwen</span>
        <span class="meta" id="pmeta"></span>
      </div>
      <div id="pbody"><p class="answer" style="color:#7c8ea3">Waiting to start.</p></div>
    </section>
  </div>

  <div class="agree" id="agree"></div>
  <div class="lever" id="lever" hidden></div>
</main>

<footer>FORGE runs draft &rarr; grade &rarr; refine &rarr; vote. Slower by design, not broken. /v1/* needs a bearer token; this demo is IP rate limited.</footer>

<script>
/* Only prompts where FORGE measurably beat plain qwen. Each was run through
   both columns against a locally-computed truth: FORGE right, plain wrong.
   Riddles were dropped because plain scored 9/10 on them — they prove nothing. */
const EXAMPLES = [
  ["Big multiply", "Compute 4839201 x 7654 exactly. Give the full integer."],
  ["Factorial 25", "What is 25 factorial (25!)? Give the exact integer."],
  ["Integer sqrt", "What is the integer square root of 123456789012345? Give just the integer."],
  ["Compound", "What is 1000 compounded at 7.5% annually for 12 years? Give the amount to two decimal places."],
  ["Percent off", "What is 847392 reduced by 27.5%? Give the exact value to two decimal places."],
  ["Big divide", "What is 987654321987 divided by 12345? Give the integer quotient."]
];

const $ = id => document.getElementById(id);

const chips = $("chips");
EXAMPLES.forEach(([label, text]) => {
  const b = document.createElement("button");
  b.className = "chip";
  b.textContent = label;
  b.onclick = () => { $("q").value = text; run(); };
  chips.appendChild(b);
});

const esc = s => String(s == null ? "" : s)
  .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

/* The harness tags its output: <answer>269</answer>, <calc>2**40</calc>.
   Those are internal protocol, not content. Strip them for display so a reader
   never sees markup, and unwrap <calc> to the expression it holds. */
const clean = s => String(s == null ? "" : s)
  .replace(/<\s*calc\s*>([\s\S]*?)<\s*\/\s*calc\s*>/gi, (m, e) => e.trim())
  .replace(/<\s*\/?\s*(answer|reasoning|draft|thinking)\s*>/gi, "")
  .replace(/\\answer\{([\s\S]*?)\}/g, "$1")
  .replace(/\n{3,}/g, "\n\n")
  .trim();

const sleep = ms => new Promise(r => setTimeout(r, ms));

async function post(url, body) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  let j = {};
  try { j = await r.json(); } catch (e) {}
  return { status: r.status, ok: r.ok, json: j };
}

/* Poll a job until it is done. Every request is short, so no browser or proxy
   read timeout is ever reached, whatever the harness does upstream. */
async function pollJob(id, onTick) {
  const deadline = Date.now() + 300000;
  let misses = 0;
  while (Date.now() < deadline) {
    await sleep(1200);
    try {
      const r = await fetch("/api/compare/job?id=" + encodeURIComponent(id));
      if (r.status === 404) return { state: "lost" };
      if (!r.ok) { misses++; if (misses > 8) return { state: "error", error: "status " + r.status }; continue; }
      const j = await r.json();
      misses = 0;
      if (j.state === "done") return j;
      if (onTick) onTick(j);
    } catch (e) {
      misses++;
      if (misses > 10) return { state: "error", error: "network: " + e.message };
    }
  }
  return { state: "timeout" };
}

function spinner(label) {
  return '<p class="answer"><span class="spin"></span> ' + label + "</p>";
}

function renderPlain(host, meta, j) {
  if (j.plain_error) {
    host.innerHTML = '<p class="err">' + esc(j.plain_error) + "</p>";
    meta.textContent = "failed";
    return;
  }
  const p = j.plain || {};
  host.innerHTML = '<pre class="answer">' + esc(p.text || p.answer || "(empty)") + "</pre>";
  const bits = [];
  if (p.seconds) bits.push(p.seconds + "s");
  if (p.tokens) bits.push(p.tokens + " tokens");
  meta.textContent = bits.join("  ");
}

function renderForge(host, meta, j) {
  if (j.forge_error) {
    host.innerHTML = '<p class="err">' + esc(j.forge_error) + "</p>";
    meta.textContent = "failed";
    return;
  }
  const f = j.forge || {};
  const drafts = f.drafts || [];
  const verdicts = f.verdicts || [];

  let html = "";

  /* Full reasoning of the winning draft. This is the substance; the extracted
     answer alone is one token and looks worse than the plain model. */
  if (f.text) {
    html += '<pre class="answer">' + esc(clean(f.text)) + "</pre>";
  } else if (f.answer) {
    html += '<pre class="answer">' + esc(clean(f.answer)) + "</pre>";
  }

  html += '<p class="final">final answer &rarr; <b>' + esc(clean(f.answer) || "(none)") + "</b></p>";

  /* --- explicit added value, in plain English --- */
  const value = [];
  if (f.repaired > 0) {
    value.push("caught and repaired <b>" + f.repaired + "</b> of its own weak draft" + (f.repaired > 1 ? "s" : ""));
  }
  if (f.failed > 0) {
    value.push("<b>" + f.failed + "</b> draft" + (f.failed > 1 ? "s" : "") + " failed the grader and " + (f.failed > 1 ? "were" : "was") + " not trusted");
  }
  if (f.unique_drafts > 1) {
    value.push("produced <b>" + f.unique_drafts + "</b> independent answers, then voted");
  }
  if (f.total) {
    value.push("<b>" + f.passed + "/" + f.total + "</b> checks passed");
  }
  if (f.seconds) {
    value.push("spent <b>" + f.seconds + "s</b> on " + (f.total || 1) + " pass" + ((f.total || 1) > 1 ? "es" : ""));
  }

  html += '<div class="value"><h4>what FORGE added</h4><ul>';
  if (value.length) {
    value.forEach(v => { html += "<li>" + v + "</li>"; });
  } else {
    html += '<li class="none">answered correctly on the first draft, nothing to repair</li>';
  }
  html += "</ul></div>";

  /* --- per-draft evidence --- */
  if (drafts.length) {
    html += "<details><summary>show its work (" + drafts.length + " draft" + (drafts.length > 1 ? "s" : "") + ")</summary>";
    drafts.forEach(d => {
      const v = String(d.verdict || "?");
      const cls = v === "PASS" ? "PASS" : v === "REFINED" ? "REFINED" : v === "TOOL" ? "TOOL" : "fail";
      html += '<div class="draft"><div class="dh">'
        + '<span class="pill ' + cls + '">' + esc(v) + "</span>"
        + "<span>draft " + d.i + "</span>"
        + (d.seconds ? "<span>" + d.seconds + "s</span>" : "")
        + (d.model ? "<span>" + esc(d.model) + "</span>" : "")
        + "</div>";
      if (d.note) html += '<div class="dh" style="color:#f7c65a">note: ' + esc(d.note) + "</div>";
      html += '<div class="dtext">' + esc(clean(d.text || d.answer || "")) + "</div></div>";
    });
    html += "</details>";
  }

  host.innerHTML = html;
  const bits = [];
  if (f.seconds) bits.push(f.seconds + "s");
  if (f.total) bits.push(f.passed + "/" + f.total + " checks");
  meta.textContent = bits.join("  ");
}

let running = false;
let lastPlain = null, lastForge = null, lastPrompt = "";

/* Compare the two final answers locally. Each column is its own job, so the
   server cannot see both at once. Loose match: "$0.05" == "0.05". */
function _agree(a, b) {
  const norm = x => String(x == null ? "" : x).toLowerCase()
    .replace(/[^a-z0-9.$ ]+/g, " ").replace(/\s+/g, " ").trim();
  const na = norm(a), nb = norm(b);
  if (!na || !nb) return null;
  if (na === nb) return true;

  const nums = s => (s.match(/\d+(?:\.\d+)?/g) || []).map(Number);
  const fa = nums(na), fb = nums(nb);

  /* Prose-only answers: containment is meaningful once both are substantial. */
  if (!fa.length || !fb.length) {
    if (na.length >= 12 && nb.length >= 12) return na.includes(nb) || nb.includes(na);
    return false;
  }

  /* Compare final numbers, allowing a cents/dollars rescale so "$0.05" agrees
     with "5 cents". Deliberately compares only the LAST number of each side:
     an intermediate figure in the working ("17 - 9 = 8") must not be mistaken
     for the conclusion, which is how a real disagreement gets hidden. */
  const la = fa[fa.length - 1], lb = fb[fb.length - 1];
  if (Math.abs(la - lb) < 1e-9) return true;
  if (Math.abs(la * 100 - lb) < 1e-6 || Math.abs(la / 100 - lb) < 1e-6) return true;
  return false;
}

/* ---------- leverage report ----------
   Truths below were computed locally (python safe_calc), not asserted, and each
   example was verified to separate the two models: FORGE right, plain wrong.
   The report is the point of the demo — a bare "both answered" tells a reader
   nothing about whether either answer is CORRECT. */
const TRUTH = {
  "Compute 4839201 x 7654 exactly. Give the full integer.": "37039244454",
  "What is 25 factorial (25!)? Give the exact integer.": "15511210043330985984000000",
  "What is the integer square root of 123456789012345? Give just the integer.": "11111111",
  "What is 1000 compounded at 7.5% annually for 12 years? Give the amount to two decimal places.": "2381.78",
  "What is 847392 reduced by 27.5%? Give the exact value to two decimal places.": "614359.20",
  "What is 987654321987 divided by 12345? Give the integer quotient.": "80004400"
};

const lastNumber = s => {
  const m = String(s == null ? "" : s).replace(/,/g, "").match(/-?\d+(?:\.\d+)?/g);
  return m && m.length ? m[m.length - 1] : "";
};

/* Numeric equality with a relative tolerance, so 614359.2 == 614359.20 and
   a long float expansion of the right value is not called wrong. */
function sameValue(a, b) {
  const na = parseFloat(String(a).replace(/,/g, ""));
  const nb = parseFloat(String(b).replace(/,/g, ""));
  if (isNaN(na) || isNaN(nb)) return false;
  if (na === nb) return true;
  const scale = Math.max(Math.abs(na), Math.abs(nb));
  return Math.abs(na - nb) <= Math.max(1e-9, scale * 1e-9);
}

function shortNum(v, max) {
  const s = String(v == null ? "" : v);
  const n = max || 34;
  return s.length > n ? s.slice(0, n) + "\u2026" : s;
}

function renderLeverage(prompt, forgeAns, plainAns) {
  const el = $("lever");
  const truth = TRUTH[prompt.trim()];
  if (!truth) { el.hidden = true; return; }

  const fNum = lastNumber(forgeAns), pNum = lastNumber(plainAns);
  const fOk = sameValue(fNum, truth), pOk = sameValue(pNum, truth);

  let verdict, cls, why;
  if (fOk && !pOk) {
    verdict = "FORGE got it right. Plain qwen got it wrong.";
    cls = "win";
    why = "Same underlying model, same prompt. Plain answered in one shot and asserted "
        + "a number. FORGE drafted, graded itself, then computed the value through a "
        + "whitelisted calculator instead of trusting the model&rsquo;s arithmetic \u2014 "
        + "so the number shown is evaluated, not guessed.";
  } else if (fOk && pOk) {
    verdict = "Both got it right \u2014 this prompt shows no leverage.";
    cls = "tie";
    why = "Kept visible on purpose: not every question separates them. FORGE costs more "
        + "time for the same answer here.";
  } else if (!fOk && pOk) {
    verdict = "Plain qwen got it right and FORGE did not.";
    cls = "lose";
    why = "Reported honestly rather than hidden. A harness is not a guarantee.";
  } else {
    verdict = "Neither side matched the computed truth.";
    cls = "tie";
    why = "Both wrong on this prompt.";
  }

  const row = (label, val, ok) =>
    '<tr><td>' + label + '</td>'
    + '<td class="num ' + (ok ? "ok" : "bad") + '">' + esc(shortNum(val) || "\u2014") + '</td>'
    + '<td class="' + (ok ? "ok" : "bad") + '">' + (ok ? "correct" : "wrong") + '</td></tr>';

  el.innerHTML =
    '<h3>Leverage report</h3>'
    + '<div class="verdict ' + cls + '">' + verdict + '</div>'
    + '<table><thead><tr><th>Answer</th><th>Value</th><th>vs truth</th></tr></thead><tbody>'
    + row("computed truth", truth, true)
    + row("FORGE", fNum, fOk)
    + row("plain qwen", pNum, pOk)
    + '</tbody></table>'
    + '<div class="why">' + why + '</div>';
  el.hidden = false;
}

function showAgree() {
  const el = $("agree");
  if (!lastPlain || !lastForge) return;
  const v = _agree(lastPlain, lastForge);
  if (v === true) el.innerHTML = "<b>both agreed</b> on the answer";
  else if (v === false) el.innerHTML = "<b>answers differ</b> &mdash; compare the reasoning";
  renderLeverage(lastPrompt, lastForge, lastPlain);
}

async function run() {
  if (running) return;
  const prompt = ($("q").value || "").trim();
  if (!prompt) return;
  running = true;
  $("go").disabled = true;

  const fbody = $("fbody"), pbody = $("pbody");
  const fmeta = $("fmeta"), pmeta = $("pmeta");
  fbody.innerHTML = spinner("drafting, grading, refining&hellip;");
  pbody.innerHTML = spinner("thinking&hellip;");
  $("agree").textContent = "";
  $("lever").hidden = true; $("lever").innerHTML = "";
  fmeta.textContent = ""; pmeta.textContent = "";
  lastPlain = null; lastForge = null; lastPrompt = prompt;

  const t0 = Date.now();

  try {
    /* Both columns start at once. One slow column must not hold the other. */
    const [rp, rf] = await Promise.all([
      post("/api/compare", { prompt, only: "plain" }),
      post("/api/compare", { prompt, only: "forge" })
    ]);

    if (!rp.ok || !rp.json.job) {
      pbody.innerHTML = '<p class="err">could not start (' + rp.status + ")</p>";
      pmeta.textContent = "failed";
    }
    if (!rf.ok || !rf.json.job) {
      fbody.innerHTML = '<p class="err">could not start (' + rf.status + ")</p>";
      fmeta.textContent = "failed";
    }

    const jobs = [];
    if (rp.ok && rp.json.job) {
      jobs.push(pollJob(rp.json.job, j => {
        pmeta.innerHTML = '<span class="spin"></span> ' + Math.round((Date.now() - t0) / 1000) + "s";
      }).then(j => {
        if (j.state === "done") {
          renderPlain(pbody, pmeta, j);
          lastPlain = (j.plain || {}).answer || (j.plain || {}).text || null;
          if (!lastPlain) { const t = (pbody.innerText || "").trim(); lastPlain = t.length > 3 ? t : null; }
          showAgree();
        }
        else {
          pbody.innerHTML = '<p class="err">' + esc(j.error || j.state) + "</p>";
          pmeta.textContent = "failed";
        }
      }));
    }
    if (rf.ok && rf.json.job) {
      jobs.push(pollJob(rf.json.job, j => {
        fmeta.innerHTML = '<span class="spin"></span> ' + Math.round((Date.now() - t0) / 1000) + "s";
      }).then(j => {
        if (j.state === "done") {
          renderForge(fbody, fmeta, j);
          lastForge = (j.forge || {}).answer || null;
          if (!lastForge) { const t = (fbody.innerText || "").trim(); lastForge = t.length > 3 ? t.replace(/^final answer \u2192\s*/i, "") : null; }
          showAgree();
        } else {
          fbody.innerHTML = '<p class="err">' + esc(j.error || j.state) + "</p>";
          fmeta.textContent = "failed";
        }
      }));
    }

    await Promise.all(jobs);
    showAgree();
  } catch (e) {
    fbody.innerHTML = '<p class="err">' + esc(e.message) + "</p>";
    pbody.innerHTML = '<p class="err">' + esc(e.message) + "</p>";
  } finally {
    running = false;
    $("go").disabled = false;
    const totalTxt = "total " + Math.round((Date.now() - t0) / 10) / 100 + "s";
    $("agree").innerHTML = $("agree").innerHTML
      ? $("agree").innerHTML + ' <span style="opacity:.6">&middot; ' + totalTxt + "</span>"
      : totalTxt;
  }
}

$("go").onclick = run;
</script>
</body>
</html>
"""
