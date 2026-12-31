"""The dashboard with a chat box. Run:  python -m uvicorn rag.webchat:app"""
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from dashboard.api import app
from dashboard.frontend import INDEX_HTML
from rag.agent import respond

SOURCES = {"first_aid": "First aid guidance", "guard": "Safety rule",
           "hourly": "Hourly forecast", "router": "Ward forecast",
           "intent": "General guidance", "llm": "AI model"}


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


@app.post("/api/chat")
def chat(body: Question):
    try:
        reply, by = respond(body.question.strip())
    except Exception as error:
        print(f"chat error: {error!r}")
        return {"reply": "Abhi jawab nahi de pa raha. Emergency mein 108 par call karein.",
                "source": "Error", "urgent": False}
    return {"reply": reply, "source": SOURCES.get(by, by),
            "urgent": by == "first_aid"}


WIDGET = r"""
<style>
#hc-orb,#hc-panel{position:fixed;right:20px;z-index:1000;font-family:'Space Grotesk',system-ui,sans-serif}
#hc-orb{bottom:52px;width:66px;height:66px;border-radius:50%;border:0;cursor:pointer;color:#fff;
  background:conic-gradient(from 0deg,#2c7bb6,#a6d96a,#fdae61,#d7191c,#2c7bb6);
  box-shadow:0 0 28px #fdae6188;animation:hc-spin 8s linear infinite}
#hc-orb span{position:absolute;inset:5px;border-radius:50%;background:#0d121b;display:grid;place-items:center;
  font-weight:700;font-size:15px;animation:hc-spin 8s linear infinite reverse}
#hc-panel{bottom:130px;width:min(400px,calc(100vw - 32px));height:min(600px,calc(100vh - 150px));
  display:none;flex-direction:column;color:#eaf2fb;border-radius:22px;border:1px solid transparent;
  background:linear-gradient(#0d121bee,#0d121bee) padding-box,
    linear-gradient(150deg,#2c7bb6,#a6d96a55,#fdae61,#d7191c) border-box;
  backdrop-filter:blur(16px);box-shadow:0 24px 70px #000a}
#hc-panel.open{display:flex;animation:hc-in .25s ease-out}
#hc-panel button{width:auto;margin:0;flex:none}
#hc-input{min-width:0;margin:0}
#hc-head{display:flex;justify-content:space-between;align-items:center;padding:16px 18px 10px}
#hc-head b{font-size:19px}#hc-head small{display:block;color:#8fa3b8;font-size:12px}
#hc-close{background:none;border:0;color:#8fa3b8;font-size:24px;cursor:pointer}
#hc-bar{height:3px;margin:0 18px;border-radius:3px;background:linear-gradient(90deg,#2c7bb6,#a6d96a,#ffffbf,#fdae61,#d7191c)}
#hc-log{flex:1;overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:10px}
.hc-msg{max-width:88%;padding:10px 13px;border-radius:16px;font-size:14px;line-height:1.5;white-space:pre-wrap}
.hc-bot{align-self:flex-start;background:#18222f;border-bottom-left-radius:4px}
.hc-me{align-self:flex-end;background:#1d5f94;border-bottom-right-radius:4px}
.hc-urgent{border:1px solid #ff5a5f;box-shadow:0 0 18px #d7191c66}
.hc-tag{display:block;margin-top:6px;color:#8fa3b8;font-size:11px}
.hc-wait{animation:hc-pulse 1s ease-in-out infinite alternate}
#hc-chips{display:flex;flex-wrap:wrap;gap:6px;padding:0 14px 10px}
#hc-chips button{flex:none;background:#131b27;color:#cfe0f2;border:1px solid #2b3b50;border-radius:99px;
  padding:7px 12px;font-size:12px;cursor:pointer}
#hc-row{display:flex;gap:8px;padding:0 14px 8px}
#hc-input{flex:1;background:#131b27;border:1px solid #2b3b50;border-radius:14px;color:#fff;padding:12px;font-size:14px}
#hc-send{border:0;border-radius:14px;padding:0 18px;cursor:pointer;font-weight:700;color:#0d121b;
  background:linear-gradient(135deg,#a6d96a,#fdae61)}
#hc-note{text-align:center;color:#8fa3b8;font-size:11px;padding:0 14px 12px}
#hc-panel button:focus-visible,#hc-orb:focus-visible,#hc-input:focus-visible{outline:2px solid #4da3ff;outline-offset:2px}
@keyframes hc-spin{to{transform:rotate(360deg)}}
@keyframes hc-in{from{opacity:0;transform:translateY(16px) scale(.97)}}
@keyframes hc-pulse{to{opacity:.4}}
@media (prefers-reduced-motion:reduce){#hc-orb,#hc-orb span,#hc-panel.open,.hc-wait{animation:none}}
</style>
<button id="hc-orb" aria-label="Open heat assistant"><span>Ask</span></button>
<section id="hc-panel" aria-label="Heat assistant">
  <div id="hc-head"><div><b>HeatSafe AI</b><small>English, हिंदी, Hinglish</small></div>
    <button id="hc-close" aria-label="Close">&times;</button></div>
  <div id="hc-bar"></div>
  <div id="hc-log" aria-live="polite"></div>
  <div id="hc-chips">
    <button>Kal Odhav mein kaam karna safe hai?</button>
    <button>आज दोपहर पालडी में कितनी गर्मी है?</button>
    <button>Which ward has the lowest heat today?</button>
    <button>Loo lag jaye to kya karein?</button>
  </div>
  <div id="hc-row"><input id="hc-input" maxlength="500" placeholder="Apna sawal likhiye" aria-label="Sawal">
    <button id="hc-send">Send</button></div>
  <div id="hc-note">Forecast only, not medical advice. Emergency: call 108.</div>
</section>
<script>
(() => {
  const $ = id => document.getElementById(id);
  const panel = $('hc-panel'), log = $('hc-log'), input = $('hc-input');
  let busy = false;
  function add(text, cls) {
    const el = document.createElement('div');
    el.className = 'hc-msg ' + cls;
    el.textContent = text;
    log.appendChild(el);
    log.scrollTop = log.scrollHeight;
    return el;
  }
  async function send(text) {
    text = text.trim();
    if (!text || busy) return;
    busy = true;
    input.value = '';
        $('hc-chips').style.display = 'none';
    add(text, 'hc-me');
    const wait = add('Data dekh raha hoon...', 'hc-bot hc-wait');
    try {
      const res = await fetch('/api/chat', {method: 'POST',
        headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question: text})});
      if (!res.ok) throw new Error(res.status);
      const data = await res.json();
      wait.textContent = data.reply;
      wait.className = 'hc-msg hc-bot' + (data.urgent ? ' hc-urgent' : '');
      const tag = document.createElement('span');
      tag.className = 'hc-tag';
      tag.textContent = data.source;
      wait.appendChild(tag);
    } catch (e) {
      wait.textContent = 'Server se jawab nahi mila. Emergency mein 108 par call karein.';
      wait.className = 'hc-msg hc-bot';
    }
    busy = false;
    log.scrollTop = log.scrollHeight;
  }
  $('hc-orb').onclick = () => { panel.classList.toggle('open'); input.focus(); };
  $('hc-close').onclick = () => panel.classList.remove('open');
  $('hc-send').onclick = () => send(input.value);
  input.onkeydown = e => { if (e.key === 'Enter' && !e.isComposing) send(input.value); };
  document.querySelectorAll('#hc-chips button').forEach(b => b.onclick = () => send(b.textContent));
  add('Namaste! Ahmedabad ke ward ki garmi ke baare mein poochiye.', 'hc-bot');
})();
</script>
"""

# Replace the plain dashboard page with the same page plus the chat box.
app.router.routes = [r for r in app.router.routes if getattr(r, "path", None) != "/"]


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_HTML.replace("</body>", WIDGET + "</body>")
