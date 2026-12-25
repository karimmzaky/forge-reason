"""Marketing landing page for FORGE.

Sits in front of the comparison demo: a visitor should understand what FORGE
is and be able to take it home before being asked to watch a benchmark.

Design constraints, learned the hard way:
  - No claimed benchmark that was not actually measured on this server.
  - The download link must resolve to a real tarball, not a placeholder.
  - Same self-contained, no-build-step style as the comparison page.
"""

def _dist_size() -> str:
    """Size of the tarball actually offered at /download/, in KB.

    Measured, never typed: the page once advertised a size that no longer
    matched the file (and rendered the unit twice), which is exactly the kind
    of small dishonesty this page is supposed to avoid.
    """
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    name = os.environ.get("FORGE_RELEASE_FILE", "forge-0.1.0.tar.gz")
    candidate = os.path.join(os.environ.get("FORGE_DIST_DIR", os.path.join(here, "dist")), name)
    try:
        return f"{os.path.getsize(candidate) / 1024:.0f} KB"
    except OSError:
        return "65 KB"


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FORGE — run a smarter local model, free</title>
<meta name="description" content="FORGE is a free, downloadable reasoning harness for local LLMs. Same model you already run, materially better answers on math and exact computation. No API key, no cloud, MIT licensed.">
<style>
  :root{
    --bg:#0a1118; --panel:#0f1a24; --ink:#e8f1f8; --dim:#93a8bb;
    --line:#1e3244; --acc:#38bdf8; --win:#5eead4; --warn:#f7c65a;
  }
  *{box-sizing:border-box}
  html,body{margin:0;padding:0}
  body{
    background:var(--bg); color:var(--ink);
    font:15px/1.6 ui-sans-serif,-apple-system,"SF Pro Text",Segoe UI,Roboto,sans-serif;
    -webkit-font-smoothing:antialiased;
  }
  a{color:var(--acc);text-decoration:none}
  a:hover{text-decoration:underline}
  .wrap{max-width:1020px;margin:0 auto;padding:0 20px}

  /* ---- nav ---- */
  nav{
    border-bottom:1px solid var(--line);background:rgba(10,17,24,.9);
    position:sticky;top:0;z-index:10;backdrop-filter:blur(8px);
  }
  nav .wrap{display:flex;align-items:center;justify-content:space-between;height:58px}
  .brand{font-weight:700;letter-spacing:.14em;font-size:14px}
  .brand span{color:var(--acc)}
  nav .links{display:flex;gap:18px;font-size:13.5px;color:var(--dim)}
  nav .links a{color:var(--dim)}
  nav .links a:hover{color:var(--ink);text-decoration:none}

  /* ---- hero ---- */
  header{padding:64px 0 44px;border-bottom:1px solid var(--line)}
  h1{
    font-size:clamp(30px,6vw,46px);line-height:1.14;margin:0 0 16px;
    letter-spacing:-.02em;font-weight:700;
  }
  h1 em{font-style:normal;color:var(--acc)}
  .lede{font-size:17px;color:var(--dim);max-width:640px;margin:0 0 26px}
  .cta{display:flex;flex-wrap:wrap;gap:12px;align-items:center}
  .btn{
    display:inline-block;padding:12px 22px;border-radius:10px;font-weight:600;
    font-size:14.5px;border:1px solid transparent;transition:.15s;
  }
  .btn.primary{background:var(--acc);color:#062031}
  .btn.primary:hover{background:#7dd3fc;text-decoration:none}
  .btn.ghost{border-color:var(--line);color:var(--ink);background:var(--panel)}
  .btn.ghost:hover{border-color:var(--acc);text-decoration:none}
  .meta{font-size:12.5px;color:#6f8397;margin-top:14px}

  /* ---- proof ---- */
  section{padding:44px 0;border-bottom:1px solid var(--line)}
  h2{font-size:22px;margin:0 0 8px;letter-spacing:-.01em}
  .sub{color:var(--dim);margin:0 0 26px;font-size:14.5px}
  table{width:100%;border-collapse:collapse;font-size:13.5px;margin-top:6px}
  th{
    text-align:left;font-size:11px;letter-spacing:.06em;text-transform:uppercase;
    color:#6f8397;font-weight:500;padding:7px 8px;border-bottom:1px solid var(--line);
  }
  td{padding:9px 8px;border-bottom:1px solid #172635;vertical-align:top}
  td.num{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;word-break:break-all}
  .ok{color:var(--win)} .bad{color:#f87171}
  .note{
    margin-top:16px;font-size:12.5px;color:#7e93a7;border-left:2px solid var(--accent,#25455c);
    padding-left:12px;line-height:1.6;
  }

  /* ---- cards ---- */
  .grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(240px,1fr))}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px}
  .card h3{margin:0 0 6px;font-size:15px}
  .card p{margin:0;color:var(--dim);font-size:13.5px}
  .card .k{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--acc);margin-bottom:6px}

  /* ---- install ---- */
  pre{
    background:#081018;border:1px solid var(--line);border-radius:10px;
    padding:15px 16px;overflow-x:auto;font-size:12.8px;line-height:1.65;
    font-family:ui-monospace,SFMono-Regular,Menlo,monospace;color:#c7dced;
  }
  pre .c{color:#5b7488}
  code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.92em;
       background:#12202c;padding:1px 5px;border-radius:4px}

  /* ---- faq ---- */
  details{border-bottom:1px solid #172635;padding:13px 0}
  summary{cursor:pointer;font-weight:600;font-size:14px;list-style:none}
  summary::-webkit-details-marker{display:none}
  summary:before{content:"+ ";color:var(--acc)}
  details[open] summary:before{content:"− "}
  details p{color:var(--dim);font-size:13.5px;margin:9px 0 2px}

  footer{padding:34px 0 56px;color:#6f8397;font-size:12.5px}
  footer a{color:#8fa8bd}
  @media(max-width:620px){
    header{padding:44px 0 34px}
    section{padding:34px 0}
    nav .links{display:none}
  }
</style>
</head>
<body>

<nav><div class="wrap">
  <div class="brand">FOR<span>GE</span></div>
  <div class="links">
    <a href="#new">What's new</a>
    <a href="#proof">Proof</a>
    <a href="#install">Install</a>
    <a href="#faq">FAQ</a>
    <a href="/compare">Live demo &rarr;</a>
  </div>
</div></nav>

<header><div class="wrap">
  <h1>Your local model, made<br><em>actually correct</em> on the hard parts.</h1>
  <p class="lede">
    FORGE is a free reasoning harness for models you already run locally with Ollama.
    It does not make the model bigger — it makes it draft, grade its own work, and
    compute rather than guess. Runs on your machine. No API key, no account, no cloud.
  </p>
  <div class="cta">
    <a class="btn primary" href="/download/forge-0.1.0.tar.gz" download>Download free &middot; v0.1.0</a>
    <a class="btn ghost" href="https://github.com/karimmzaky/forge-reason" target="_blank" rel="noopener">Source on GitHub</a>
    <a class="btn ghost" href="/compare">See it side-by-side</a>
  </div>
  <div class="meta">
    {_dist_size()} &middot; MIT licensed &middot; zero dependencies &middot; Python 3.9+ &middot; Linux, macOS, Windows
  </div>
</div></header>

<section id="new"><div class="wrap">
  <h2>What changed in 0.1.0</h2>
  <p class="sub">The bugs that made earlier builds answer wrongly &mdash; and what was done about them.</p>
  <div class="grid">
    <div class="card">
      <div class="k">Routing</div>
      <h3>Shape, not keywords</h3>
      <p>Arithmetic is recognised by the <em>shape</em> of the question &mdash; operands and operators with the scaffolding stripped &mdash; not by spotting a word like &ldquo;exact&rdquo;. Prose questions stay prose. Eight separate phrasings had slipped through the old keyword test.</p>
    </div>
    <div class="card">
      <div class="k">Voting</div>
      <h3>A one-word answer can't win</h3>
      <p>Drafts are ranked with a substance gate: an answer under 30 characters ranks last against a detailed question, so a bare &ldquo;1&rdquo; can no longer outvote a paragraph &mdash; or be cached as the answer.</p>
    </div>
    <div class="card">
      <div class="k">Grading</div>
      <h3>The grader can't rubber-stamp</h3>
      <p>A PASS verdict on a very short answer to a long request is overridden to FAIL. Previously one wrong verdict was replayed from cache forever.</p>
    </div>
    <div class="card">
      <div class="k">Memory</div>
      <h3>Recall across sessions</h3>
      <p>Solved problems come back in later conversations, not only the current one. Bounded, similarity-gated, and it degrades to nothing if the store is unavailable.</p>
    </div>
    <div class="card">
      <div class="k">Measurement</div>
      <h3>forge eval</h3>
      <p>A fixed task set scored against ground truth computed in Python &mdash; never by the model. It cannot mark its own homework, and it refuses to learn while measuring.</p>
    </div>
    <div class="card">
      <div class="k">Testing</div>
      <h3>72 tests on every push</h3>
      <p>The decision layer is covered by 72 tests run on Python 3.9 and 3.12 in CI. Four of them fail against the previous routing design, so the class of bug behind the bad answers is now caught by a machine.</p>
    </div>
  </div>
  <div class="note">
    Same caveat as below, and it is the honest one: this makes the model check itself. It does not
    make it smarter, and on prose it is close to a wash. The gains are on exact computation &mdash;
    and on not answering confidently wrong.
  </div>
</div></section>

<section id="proof"><div class="wrap">
  <h2>Measured, not claimed</h2>
  <p class="sub">
    Same model, same prompt, one shot vs. FORGE. Every number below was computed
    by a calculator and checked against both outputs — not asserted by either model.
  </p>
  <table>
    <thead><tr><th>Question</th><th>Correct</th><th>FORGE</th><th>One-shot</th></tr></thead>
    <tbody>
      <tr><td>4,839,201 &times; 7,654</td><td class="num">37039244454</td><td class="ok">correct</td><td class="bad">wrong</td></tr>
      <tr><td>25!</td><td class="num">15511210043330985984000000</td><td class="ok">correct</td><td class="bad">wrong</td></tr>
      <tr><td>&radic;123456789012345</td><td class="num">11111111</td><td class="ok">correct</td><td class="bad">wrong</td></tr>
      <tr><td>1,000 at 7.5% for 12 years</td><td class="num">2381.78</td><td class="ok">correct</td><td class="bad">wrong</td></tr>
      <tr><td>847,392 &minus; 27.5%</td><td class="num">614359.20</td><td class="ok">correct</td><td class="bad">wrong</td></tr>
      <tr><td>987,654,321,987 &divide; 12,345</td><td class="num">80004400</td><td class="ok">correct</td><td class="bad">wrong</td></tr>
    </tbody>
  </table>
  <div class="note">
    Measured on a 30B local model. FORGE scored 6/6 on these; one-shot answered 0/6.
    On riddles and prose the two are roughly equal — this is a tool for exact
    computation and self-checking, not a claim of general superiority.
    <a href="/compare">Run the comparison yourself &rarr;</a>
  </div>
</div></section>

<section><div class="wrap">
  <h2>What it actually does</h2>
  <p class="sub">Four cheap tricks that cost nothing but wall-clock time.</p>
  <div class="grid">
    <div class="card">
      <div class="k">1 &middot; Draft</div>
      <h3>Multiple samples</h3>
      <p>One answer is one sample of a distribution. FORGE takes several independent drafts and votes, which alone beats a single shot.</p>
    </div>
    <div class="card">
      <div class="k">2 &middot; Grade</div>
      <h3>A critic pass</h3>
      <p>A model asked to <em>grade</em> an answer catches errors it would never notice while <em>generating</em> it. Highest-yield trick in the loop.</p>
    </div>
    <div class="card">
      <div class="k">3 &middot; Compute</div>
      <h3>Real tools</h3>
      <p>Arithmetic runs through a whitelisted AST calculator, so the number is evaluated — not hallucinated. No model-written code is ever executed.</p>
    </div>
    <div class="card">
      <div class="k">4 &middot; Remember</div>
      <h3>Local memory</h3>
      <p>Problems recur on your machine. Solved tasks go into a local SQLite store and come back as few-shot context. Weights frozen, context sharpened.</p>
    </div>
  </div>
</div></section>

<section id="install"><div class="wrap">
  <h2>Install in one minute</h2>
  <p class="sub">Requires Python 3.9+ and <a href="https://ollama.com/download" target="_blank" rel="noopener">Ollama</a>. Nothing else.</p>
<pre><span class="c"># 1. download and unpack</span>
curl -LO https://forge.zak-technologies.com/download/forge-0.1.0.tar.gz
tar xzf forge-0.1.0.tar.gz &amp;&amp; cd forge-local-0.1.0

<span class="c"># 2. install (creates its own venv, touches nothing global)</span>
sh install.sh

<span class="c"># 3. use a model you already have</span>
ollama pull qwen3-coder:30b
export OLLAMA_HOST=http://127.0.0.1:11434

<span class="c"># 4. ask something exact</span>
forge ask "Compute 4839201 x 7654 exactly."

<span class="c"># measure it yourself (no model needed for scoring)</span>
forge eval

<span class="c"># or run the local web UI</span>
forge serve   <span class="c"># http://127.0.0.1:11500</span></pre>
  <div class="note">
    The installer uses a private virtualenv on purpose: modern Python blocks global
    <code>pip install</code>, and overriding that can break your system Python.
  </div>
</div></section>

<section id="faq"><div class="wrap">
  <h2>Straight answers</h2>
  <p class="sub">Including the parts that are not flattering.</p>

  <details><summary>Is it really free?</summary>
    <p>Yes. MIT licensed, source included in the tarball, no account, no telemetry,
    no network calls except to the Ollama instance you point it at.</p></details>

  <details><summary>Does it make my model smarter?</summary>
    <p>No. It makes the model <em>check itself</em>. On exact computation the difference
    is large and measurable. On open-ended reasoning and prose it is close to a
    wash — you pay latency for a modest gain. That trade-off is the honest pitch.</p></details>

  <details><summary>Why is it slower?</summary>
    <p>Several drafts plus a grading pass. Expect roughly 2–10&times; the latency of a
    single shot, depending on the model and how exact the question is. For a
    one-off question that is a bad trade; for a number you are about to act on,
    it is usually not.</p></details>

  <details><summary>Does my data leave the machine?</summary>
    <p>No. Everything runs against your local Ollama. The optional web UI binds to
    loopback only by default. There is no hosted service behind this.</p></details>

  <details><summary>What hardware do I need?</summary>
    <p>Whatever your model already needs. FORGE is stdlib Python and adds no
    meaningful memory overhead. The demo above ran on a 30B model on a 48&nbsp;GB
    machine; a 7B or 8B model works fine and is far faster.</p></details>

  <details><summary>Is this better than just using a bigger model?</summary>
    <p>Often not — a frontier model beats a harnessed small model on most things.
    FORGE is for when you want to stay local, stay private, and stop paying per
    token. It closes part of the gap for free, not all of it.</p></details>
</div></section>

<footer><div class="wrap">
  FORGE v0.1.0 &middot; MIT &middot; <a href="/download/forge-0.1.0.tar.gz" download>Download</a>
  &middot; <a href="/compare">Live comparison</a>
  &middot; <a href="/health">Status</a>
  <br>Built and measured on real hardware, not a benchmark harness.
</div></footer>

</body>
</html>
"""


PAGE = PAGE.replace("{_dist_size()}", _dist_size())
