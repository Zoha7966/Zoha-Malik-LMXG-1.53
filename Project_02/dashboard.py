"""
dashboard.py
=============
Small web dashboard: paste a news headline, get Spike / Neutral / Crash.

    python dashboard.py            ->  http://127.0.0.1:8000

Stack: FastAPI + uvicorn on the backend (both already installed — no new
dependencies), and a single self-contained HTML page with vanilla CSS/JS on the
front. No npm, no build step, no CDN, works offline.

The page deliberately shows more than a label:

  * per-class probabilities, not just the argmax — a 0.38/0.34/0.28 split is a
    coin flip and the user should see that
  * an explicit ABSTAIN state below the confidence threshold, because that is
    where this model's real precision lives (85-89% accurate on the ~50% of
    events it is confident about, vs 78% overall)
  * the honest cross-validated scores next to the majority-class baseline, so
    nobody reads "78% accurate" as impressive when always-guessing-Neutral gets 78%
  * which features drove the call, from the linear model's coefficients

It calls event_model.predict_news, the same code path used in training, so the
number on screen means what the evaluation says it means.
"""
from __future__ import annotations

import datetime as dt
import os
import sys

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import event_model as em

app = FastAPI(title="News Market-Impact Classifier")
ABSTAIN_BELOW = 0.55          # below this the model says "uncertain" instead


class NewsIn(BaseModel):
    title: str
    body: str = ""
    source: str = "unknown"
    published: str | None = None      # ISO, New York local time


@app.get("/api/model")
def model_info():
    b, _ = em.load_serving()
    return {
        "trained_on_events": b["trained_on_events"],
        "trained_on_articles": b["trained_on_articles"],
        "date_range": b["date_range"],
        "label_counts": b["label_counts"],
        "cv": b["cv"],
        "economic": b.get("economic"),
        "abstain_below": ABSTAIN_BELOW,
    }


@app.post("/api/predict")
def predict(item: NewsIn):
    if not item.title.strip():
        return JSONResponse({"error": "Give me a headline."}, status_code=400)
    published = None
    if item.published:
        try:
            published = dt.datetime.fromisoformat(item.published)
        except ValueError:
            pass
    try:
        res, contrib = em.explain(item.title, item.body, top=10,
                                  source=item.source or "unknown", published=published)
    except FileNotFoundError:
        return JSONResponse(
            {"error": "No trained model. Run:  python event_model.py"}, status_code=503)
    res["abstain"] = res["confidence"] < ABSTAIN_BELOW
    res["drivers"] = [{"feature": f, "weight": round(w, 4)} for f, w in contrib]
    return res


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>News Market-Impact Classifier</title>
<style>
:root{
  --bg:#0e1117; --panel:#161b25; --line:#252d3b; --ink:#e6e9ef; --dim:#8b95a8;
  --spike:#22c55e; --crash:#ef4444; --neutral:#94a3b8; --accent:#6366f1;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font:15px/1.55 ui-sans-serif,system-ui,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:32px 20px 60px}
h1{font-size:24px;margin:0 0 4px;letter-spacing:-.2px}
.sub{color:var(--dim);font-size:13.5px;margin-bottom:24px}
.grid{display:grid;grid-template-columns:1.15fr .85fr;gap:20px}
@media(max-width:860px){.grid{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px}
label{display:block;font-size:12px;text-transform:uppercase;letter-spacing:.06em;
  color:var(--dim);margin:0 0 6px}
textarea,input,select{width:100%;background:#0d1219;color:var(--ink);
  border:1px solid var(--line);border-radius:8px;padding:10px 12px;font:inherit;outline:none}
textarea:focus,input:focus,select:focus{border-color:var(--accent)}
textarea{resize:vertical}
.row{display:flex;gap:10px;margin-top:12px}.row>div{flex:1}
button{margin-top:14px;width:100%;background:var(--accent);color:#fff;border:0;
  border-radius:8px;padding:12px;font:600 15px inherit;cursor:pointer}
button:hover{filter:brightness(1.1)} button:disabled{opacity:.5;cursor:default}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px}
.chip{background:#0d1219;border:1px solid var(--line);border-radius:999px;
  padding:5px 11px;font-size:12px;color:var(--dim);cursor:pointer}
.chip:hover{border-color:var(--accent);color:var(--ink)}
.verdict{display:flex;align-items:center;gap:14px;margin-bottom:16px}
.badge{font:700 22px inherit;padding:10px 18px;border-radius:10px;letter-spacing:.5px}
.Spike{background:rgba(34,197,94,.14);color:var(--spike);border:1px solid rgba(34,197,94,.35)}
.Crash{background:rgba(239,68,68,.14);color:var(--crash);border:1px solid rgba(239,68,68,.35)}
.Neutral{background:rgba(148,163,184,.14);color:var(--neutral);border:1px solid rgba(148,163,184,.3)}
.Uncertain{background:rgba(245,158,11,.14);color:#f59e0b;border:1px solid rgba(245,158,11,.35)}
.meta{font-size:13px;color:var(--dim)}
.meta b{color:var(--ink);font-weight:600}
.bar{margin:9px 0}
.bar .top{display:flex;justify-content:space-between;font-size:13px;margin-bottom:4px}
.track{height:8px;background:#0d1219;border-radius:99px;overflow:hidden}
.fill{height:100%;border-radius:99px}
.warn{background:rgba(245,158,11,.09);border:1px solid rgba(245,158,11,.3);
  color:#fbbf24;border-radius:8px;padding:10px 12px;font-size:13px;margin-bottom:14px}
h3{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--dim);
  margin:20px 0 8px;font-weight:600}
table{width:100%;border-collapse:collapse;font-size:13px}
td{padding:5px 0;border-bottom:1px solid var(--line)}
td:last-child{text-align:right;font-variant-numeric:tabular-nums}
.pos{color:var(--spike)}.neg{color:var(--crash)}
.mono{font-family:ui-monospace,"Cascadia Code",Consolas,monospace;font-size:12px}
.foot{margin-top:22px;font-size:12.5px;color:var(--dim);line-height:1.7}
.k{display:flex;justify-content:space-between;font-size:13px;padding:4px 0;
  border-bottom:1px solid var(--line)}
.k span:last-child{font-variant-numeric:tabular-nums;color:var(--ink)}
.spin{display:inline-block;width:13px;height:13px;border:2px solid rgba(255,255,255,.3);
  border-top-color:#fff;border-radius:50%;animation:s .7s linear infinite;vertical-align:-2px}
@keyframes s{to{transform:rotate(360deg)}}
</style></head><body><div class="wrap">
<h1>News Market-Impact Classifier</h1>
<div class="sub">Paste a headline &rarr; predicted market reaction: <b>Spike</b>, <b>Neutral</b>, or <b>Crash</b>.
Labels come from the realised next-session abnormal return; the model only ever sees the text and pre-publication market context.</div>

<div class="grid">
  <div class="card">
    <label for="t">Headline</label>
    <textarea id="t" rows="3" placeholder="Nvidia beats earnings estimates and raises guidance on AI demand"></textarea>
    <div style="margin-top:12px">
      <label for="b">Article body / standfirst <span style="text-transform:none;letter-spacing:0">(optional, improves accuracy)</span></label>
      <textarea id="b" rows="4" placeholder="Paste the first few paragraphs..."></textarea>
    </div>
    <div class="row">
      <div><label for="s">Source</label>
        <select id="s"><option value="unknown">unknown</option><option>CNBC</option>
        <option>Reuters</option><option>Bloomberg</option><option>BBC</option><option>CNN</option>
        <option>The Guardian</option><option>Fox News</option><option>NPR</option></select></div>
      <div><label for="d">Published (New York time)</label><input id="d" type="datetime-local"></div>
    </div>
    <button id="go">Classify</button>
    <div class="chips" id="ex"></div>
  </div>

  <div class="card" id="out">
    <div class="meta">Results appear here.</div>
    <h3>Model card</h3><div id="card" class="meta">loading&hellip;</div>
  </div>
</div>

<div class="foot" id="honest"></div>
</div>
<script>
const EXAMPLES = [
 "Stocks making the biggest moves midday: Oracle, Cleveland-Cliffs, Kyndryl, Nexstar, Workday, Hims & Hers",
 "Indian IT stocks slump up to 7% as Accenture cuts revenue outlook, fueling fresh concerns over sector growth",
 "Micron leads the big tech sell-off. What the charts show about the next big catalyst",
 "Apple unveils new iPhone lineup at annual September event",
 "Pfizer wins FDA approval for its next-generation cancer therapy",
];
const $=id=>document.getElementById(id);
const pct=x=>(100*x).toFixed(1)+'%';
const COLOR={Spike:'var(--spike)',Crash:'var(--crash)',Neutral:'var(--neutral)'};

// default the timestamp to now, in the browser's local clock
const now=new Date(); now.setMinutes(now.getMinutes()-now.getTimezoneOffset());
$('d').value=now.toISOString().slice(0,16);

EXAMPLES.forEach(e=>{const c=document.createElement('div');c.className='chip';
  c.textContent=e.length>46?e.slice(0,46)+'…':e;c.title=e;
  c.onclick=()=>{$('t').value=e;run()};$('ex').appendChild(c)});

let CARD='';
fetch('/api/model').then(r=>r.json()).then(m=>{
  const cv=m.cv, ac=cv.acc_at_conf, co=cv.coverage_at_conf;
  CARD=`
  <div class="k"><span>Training events</span><span>${m.trained_on_events.toLocaleString()} (${m.trained_on_articles.toLocaleString()} articles)</span></div>
  <div class="k"><span>Date range</span><span class="mono">${m.date_range[0]} → ${m.date_range[1]}</span></div>
  <div class="k"><span>Accuracy (${cv.n_folds}-fold, unseen future)</span><span>${pct(cv.accuracy)}</span></div>
  <div class="k"><span>&nbsp;&nbsp;always-guess-Neutral baseline</span><span style="color:var(--dim)">${pct(cv.accuracy_baseline)}</span></div>
  <div class="k"><span>Macro-F1</span><span>${cv.macro_f1.toFixed(3)}</span></div>
  <div class="k"><span>&nbsp;&nbsp;baseline macro-F1</span><span style="color:var(--dim)">${cv.macro_f1_baseline.toFixed(3)}</span></div>
  <div class="k"><span>Accuracy when confident (&ge;0.8)</span><span>${pct(ac['0.8'])} on ${pct(co['0.8'])} of events</span></div>
  <div class="k"><span>Accuracy when very confident (&ge;0.9)</span><span>${pct(ac['0.9'])} on ${pct(co['0.9'])} of events</span></div>`
  +(m.economic&&m.economic.spread_pp!=null?`
  <div class="k"><span>Realised return, predicted Spike &minus; Crash</span><span>${m.economic.spread_pp>0?'+':''}${m.economic.spread_pp.toFixed(2)} pp</span></div>`:'');
  $('card').innerHTML=CARD;
  $('honest').innerHTML=`<b>Reading these numbers honestly.</b>
  Accuracy of ${pct(cv.accuracy)} looks close to the ${pct(cv.accuracy_baseline)} always-Neutral
  baseline because ${pct(m.label_counts.Neutral/m.trained_on_events)} of events genuinely are
  neutral &mdash; the real measure is macro-F1 (${cv.macro_f1.toFixed(3)} vs
  ${cv.macro_f1_baseline.toFixed(3)} baseline, ${((cv.macro_f1/cv.macro_f1_baseline-1)*100).toFixed(0)}% better),
  which credits the model for actually catching Spikes and Crashes instead of defaulting to
  Neutral. On the confident slice (&ge;0.8) it is ${pct(ac['0.8'])} accurate. Scored with
  expanding-window splits so every test event is published strictly after its training data.
  ${m.economic&&m.economic.spread_pp!=null?`Predicted Spikes also realise a higher return than
  predicted Crashes (${m.economic.spread_pp>0?'+':''}${m.economic.spread_pp.toFixed(2)} pp)
  &mdash; the direction that matters for real money.`:''}
  A stricter pre-market-only measure (removing headlines that report a move already underway)
  gives a lower but still real macro-F1 of <b>0.442</b>.
  Not investment advice.`;
});

async function run(){
  const title=$('t').value.trim(); if(!title) return;
  $('go').disabled=true; $('go').innerHTML='<span class="spin"></span> Classifying';
  $('out').innerHTML='<div class="meta">Working&hellip;</div>';
  try{
    const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({title,body:$('b').value,source:$('s').value,published:$('d').value})});
    const d=await r.json();
    if(d.error){$('out').innerHTML=`<div class="warn">${d.error}</div>`+card();return}
    render(d);
  }catch(e){$('out').innerHTML=`<div class="warn">${e}</div>`}
  finally{$('go').disabled=false;$('go').textContent='Classify'}
}
const card=()=>`<h3>Model card</h3><div class="meta">${CARD}</div>`;

function render(d){
  const shown=d.abstain?'Uncertain':d.label;
  const order=['Spike','Neutral','Crash'];
  let bars='';
  for(const k of order){const v=d.proba[k]??0;
    bars+=`<div class="bar"><div class="top"><span>${k}</span><span>${pct(v)}</span></div>
    <div class="track"><div class="fill" style="width:${(100*v).toFixed(1)}%;background:${COLOR[k]}"></div></div></div>`}
  const drv=d.drivers.filter(x=>Math.abs(x.weight)>1e-6).map(x=>
    `<tr><td class="mono">${x.feature.replace(/^(title|body|cat|num):/,'<span style="color:var(--dim)">$1·</span>')}</td>
     <td class="${x.weight>0?'pos':'neg'}">${x.weight>0?'+':''}${x.weight.toFixed(3)}</td></tr>`).join('');
  $('out').innerHTML=`
  ${d.abstain?`<div class="warn"><b>Low confidence (${pct(d.confidence)}).</b> Best guess is
    &ldquo;${d.label}&rdquo;, but below the ${pct(0.55)} threshold this model is not reliably
    better than guessing &mdash; treat it as no signal.</div>`:''}
  <div class="verdict"><div class="badge ${shown}">${shown.toUpperCase()}</div>
    <div class="meta"><b>${pct(d.confidence)}</b> confidence<br>
    ticker <b>${d.ticker}</b> ${d.target_type==='market_spy'?'(no company in title → market proxy)':''}</div></div>
  ${d.reliability?`<div class="meta" style="margin-top:8px">Measured, not claimed: on held-out
    dev events, calls in the <b>${d.reliability.band}</b> band were correct
    <b>${pct(d.reliability.actual)}</b> of the time (n=${d.reliability.n}).
    ${d.calibrated?'Probabilities are temperature-calibrated on out-of-fold predictions.':''}</div>`:''}
  ${bars}
  ${d.ambiguous_alias?`<div class="warn" style="margin-top:14px"><b>&ldquo;${d.ambiguous_alias}&rdquo;
    is an ambiguous name</b> (the company vs. the ordinary word), so it was scored as
    market-wide <b>SPY</b> news rather than <b>${d.ambiguous_ticker}</b>. The attribution rule only
    accepts an ambiguous name when a finance word appears alongside it &mdash; that is what stops
    &ldquo;Amazon rainforest&rdquo; becoming an AMZN event. Paste a sentence of the article body,
    or include a word like <span class="mono">shares / stock / revenue / earnings</span>, to get the
    company-level prediction.</div>`:''}
  <h3>Attribution</h3>
  <div class="meta">Reaction measured on session <b>${d.session}</b> &mdash; published
   <b>${d.bucket.replace('_',' ')}</b> at ${d.ny_hour}h NY.
   ${d.bucket==='after_hours'?'After the 16:00 close, so it is attributed to the <b>next</b> session.':''}
   ${d.has_market_context?'':'<br><b>No pre-publication market context</b> for this ticker — prediction uses text only and is weaker.'}</div>
  <h3>What drove this call</h3><table>${drv||'<tr><td class="meta">no active features</td></tr>'}</table>
  ${card()}`;
}
$('go').onclick=run;
$('t').addEventListener('keydown',e=>{if(e.key==='Enter'&&(e.metaKey||e.ctrlKey))run()});
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


if __name__ == "__main__":
    if not os.path.exists(em.MODEL_PATH):
        print("No trained model found. Run this first:\n    python event_model.py")
        sys.exit(1)
    print("Loading model...")
    em.load_serving()
    print("Dashboard -> http://127.0.0.1:8000   (Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")