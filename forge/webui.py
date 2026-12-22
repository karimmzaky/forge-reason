"""Browser chat UI for the FORGE shim, served at "/".

Deliberately keeps the token gate intact: this page is a static shell served
without auth, and the browser supplies the bearer token itself (stored in
localStorage after the user pastes it once). That way the endpoint stays
closed to anonymous inference while still being usable by a person in a
browser. No server-side token injection, ever - that would silently turn the
public vhost into an open LLM.
"""

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FORGE - qwen3-coder:30b</title>
<style>
  :root{
    --bg:#0d1117; --panel:#161b22; --edge:#30363d; --fg:#e6edf3;
    --dim:#8b949e; --accent:#2f81f7; --user:#1f6feb; --bot:#21262d;
  }
  *{box-sizing:border-box}
  body{
    margin:0; height:100vh; display:flex; flex-direction:column;
    background:var(--bg); color:var(--fg);
    font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  }
  header{
    display:flex; align-items:center; gap:10px;
    padding:12px 16px; background:var(--panel); border-bottom:1px solid var(--edge);
    flex:0 0 auto;
  }
  header h1{font-size:15px; margin:0; font-weight:600; letter-spacing:.2px}
  .dot{width:8px;height:8px;border-radius:50%;background:#3fb950;flex:0 0 auto}
  .dot.off{background:#f85149}
  .meta{margin-left:auto; font-size:12px; color:var(--dim)}
  #tokenBar{
    padding:10px 16px; background:#1c2128; border-bottom:1px solid var(--edge);
    display:flex; gap:8px; align-items:center; flex:0 0 auto;
  }
  #tokenBar input{
    flex:1; padding:8px 10px; border-radius:6px; border:1px solid var(--edge);
    background:var(--bg); color:var(--fg); font-size:13px; font-family:ui-monospace,Menlo,monospace;
  }
  #tokenBar button{
    padding:8px 14px; border-radius:6px; border:1px solid var(--edge);
    background:var(--accent); color:#fff; font-weight:600; cursor:pointer; font-size:13px;
  }
  #log{flex:1 1 auto; overflow-y:auto; padding:18px 16px; display:flex; flex-direction:column; gap:12px}
  .msg{max-width:min(680px,88%); padding:10px 14px; border-radius:12px; white-space:pre-wrap; word-wrap:break-word}
  .user{align-self:flex-end; background:var(--user); border-bottom-right-radius:4px}
  .bot{align-self:flex-start; background:var(--bot); border:1px solid var(--edge); border-bottom-left-radius:4px}
  .err{align-self:center; background:#3d1418; border:1px solid #f85149; color:#ffb3b8; font-size:13px; max-width:90%}
  .sub{font-size:11px; color:var(--dim); margin-top:6px}
  form{
    display:flex; gap:8px; padding:12px 16px; background:var(--panel);
    border-top:1px solid var(--edge); flex:0 0 auto;
  }
  form textarea{
    flex:1; resize:none; padding:10px 12px; border-radius:8px; border:1px solid var(--edge);
    background:var(--bg); color:var(--fg); font:inherit; max-height:140px;
  }
  form button{
    padding:0 18px; border-radius:8px; border:1px solid var(--edge);
    background:var(--accent); color:#fff; font-weight:600; cursor:pointer;
  }
  form button:disabled{opacity:.5; cursor:not-allowed}
  .thinking{color:var(--dim); font-style:italic}
</style>
</head>
<body>
<header>
  <span class="dot" id="dot"></span>
  <h1>FORGE</h1>
  <span class="meta" id="meta">qwen3-coder:30b</span>
</header>

<div id="tokenBar">
  <input id="token" type="password" placeholder="Paste API token (stored only in this browser)" autocomplete="off">
  <button id="save" type="button">Save</button>
</div>

<div id="log"></div>

<form id="f">
  <textarea id="q" rows="1" placeholder="Ask FORGE anything..." autofocus></textarea>
  <button id="send" type="submit">Send</button>
</form>

<script>
(function(){
  const log = document.getElementById('log');
  const form = document.getElementById('f');
  const q = document.getElementById('q');
  const send = document.getElementById('send');
  const tokenEl = document.getElementById('token');
  const bar = document.getElementById('tokenBar');
  const dot = document.getElementById('dot');
  const KEY = 'forge_token';

  function token(){ return localStorage.getItem(KEY) || ''; }
  if (token()){ bar.style.display='none'; tokendot(true); }
  else { tokendot(false); }

  function tokendot(ok){ dot.className = ok ? 'dot' : 'dot off'; }

  document.getElementById('save').onclick = function(){
    const v = tokenEl.value.trim();
    if(!v) return;
    localStorage.setItem(KEY, v);
    bar.style.display='none';
    tokendot(true);
    add('Token saved. Ask away.', 'bot');
  };

  function add(text, cls, extra){
    const d = document.createElement('div');
    d.className = 'msg ' + cls;
    d.textContent = text;
    if (extra){
      const s = document.createElement('div');
      s.className = 'sub';
      s.textContent = extra;
      d.appendChild(s);
    }
    log.appendChild(d);
    log.scrollTop = log.scrollHeight;
    return d;
  }

  // Auto-grow the textarea.
  q.addEventListener('input', function(){
    q.style.height = 'auto';
    q.style.height = Math.min(q.scrollHeight, 140) + 'px';
  });
  // Enter sends, Shift+Enter newlines.
  q.addEventListener('keydown', function(e){
    if(e.key === 'Enter' && !e.shiftKey){ e.preventDefault(); form.requestSubmit(); }
  });

  let history = [];

  form.addEventListener('submit', async function(e){
    e.preventDefault();
    const text = q.value.trim();
    if(!text || send.disabled) return;

    if(!token()){
      tokendot(false);
      bar.style.display='flex';
      add('Add your API token above first.', 'err');
      return;
    }

    q.value=''; q.style.height='auto';
    add(text, 'user');
    history.push({role:'user', content:text});

    send.disabled = true;
    const pending = add('thinking...', 'bot thinking');
    const t0 = performance.now();

    try{
      const r = await fetch('/v1/chat/completions', {
        method:'POST',
        headers:{
          'Content-Type':'application/json',
          'Authorization':'Bearer ' + token()
        },
        body: JSON.stringify({model:'forge-reason', messages:history})
      });

      const raw = await r.text();
      if(!r.ok){
        let msg = raw;
        try{ msg = JSON.parse(raw).error.message || raw; }catch(_){}
        pending.remove();
        if(r.status === 401){
          tokendot(false);
          bar.style.display='flex';
          localStorage.removeItem(KEY);
          add('401 - token rejected. Paste it again above.', 'err');
        } else {
          add('HTTP ' + r.status + ': ' + msg, 'err');
        }
        send.disabled=false;
        return;
      }

      const j = JSON.parse(raw);
      const txt = (j.choices && j.choices[0] && j.choices[0].message.content) || '(empty reply)';
      history.push({role:'assistant', content:txt});

      const secs = ((performance.now()-t0)/1000).toFixed(1);
      let extra = secs + 's';
      if(j.forge){
        extra = secs + 's  |  ' + j.forge.route + '  |  ' + j.forge.passed + '/' + j.forge.total + ' checks';
      }
      pending.className = 'msg bot';
      pending.textContent = txt;
      const s = document.createElement('div');
      s.className='sub'; s.textContent=extra;
      pending.appendChild(s);
      log.scrollTop = log.scrollHeight;

      // Keep the window bounded so long chats stay responsive.
      while(history.length > 24) history.shift();
    }catch(err){
      pending.remove();
      add('Network error: ' + err.message, 'err');
    }finally{
      send.disabled = false;
      q.focus();
    }
  });
})();
</script>
</body>
</html>
"""
