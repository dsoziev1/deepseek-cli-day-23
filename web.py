#!/usr/bin/env python3
"""Веб-интерфейс RAG-агента (День 23) — три режима + реранк/фильтр.

Режимы: Без RAG / RAG (базовый) / RAG+ (query rewrite → поиск K_before →
реранк → фильтр по порогу → K_after). Настройки RAG+ (метод реранка, метод
rewrite, K до/после, порог) переключаются в панели. Сохранены фичи дня 22:
трасса LLM-запросов, RAG-данные, редактор вопросов, область поиска, выбор
эмбеддера. Оценка судьёй по трём режимам (корректность/полнота + лучший).

Запуск:  uvicorn web:app --reload
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from index_io import list_indexes
from rag import ask, analyze_rerankers
from eval import evaluate_one, grade_rerankers
from questions import all_questions
from config import (has_deepseek, RERANK_METHODS, REWRITE_METHODS,
                    DEFAULT_RERANK_METHOD, DEFAULT_REWRITE_METHOD,
                    DEFAULT_K_BEFORE, DEFAULT_K_AFTER, DEFAULT_THRESHOLD)
from llm_client import trace_reset, trace_get

app = FastAPI(title="День 23 — RAG + реранк/фильтр")


def _cfg(payload: dict) -> dict:
    return {
        "k_before": int(payload.get("k_before", DEFAULT_K_BEFORE)),
        "k_after": int(payload.get("k_after", DEFAULT_K_AFTER)),
        "threshold": float(payload.get("threshold", DEFAULT_THRESHOLD)),
        "rerank_method": payload.get("rerank_method", DEFAULT_RERANK_METHOD),
        "rewrite_method": payload.get("rewrite_method", DEFAULT_REWRITE_METHOD),
    }


@app.get("/indexes")
def indexes():
    return {"indexes": list_indexes(), "has_deepseek": has_deepseek(),
            "rerank_methods": RERANK_METHODS, "rewrite_methods": REWRITE_METHODS,
            "defaults": {"rerank_method": DEFAULT_RERANK_METHOD,
                         "rewrite_method": DEFAULT_REWRITE_METHOD,
                         "k_before": DEFAULT_K_BEFORE, "k_after": DEFAULT_K_AFTER,
                         "threshold": DEFAULT_THRESHOLD}}


@app.get("/questions")
def questions():
    return {"questions": all_questions()}


@app.post("/ask")
def do_ask(payload: dict):
    idx = payload["index"]
    q = payload["question"].strip()
    k = int(payload.get("k", 5))
    if not q:
        return JSONResponse({"error": "пустой вопрос"}, status_code=400)
    scope = payload.get("scope", "").strip()
    c = _cfg(payload)
    trace_reset()
    res = ask(idx, q, "all", k, scope, k_before=c["k_before"],
              k_after=c["k_after"], threshold=c["threshold"],
              rerank_method=c["rerank_method"], rewrite_method=c["rewrite_method"])
    res["trace"] = trace_get()
    return res


@app.post("/evaluate_one")
def do_eval_one(payload: dict):
    idx = payload["index"]
    k = int(payload.get("k", 5))
    q = {
        "id": payload.get("id"),
        "question": payload["question"].strip(),
        "expected_answer": payload.get("expected_answer", "").strip(),
        "scope": payload.get("scope", "").strip(),
    }
    if not q["question"]:
        return JSONResponse({"error": "пустой вопрос"}, status_code=400)
    trace_reset()
    res = evaluate_one(q, idx, k, _cfg(payload))
    res["trace"] = trace_get()
    return res


@app.post("/analyze_rerankers")
def do_analyze_rr(payload: dict):
    idx = payload["index"]
    q = payload["question"].strip()
    if not q:
        return JSONResponse({"error": "пустой вопрос"}, status_code=400)
    scope = payload.get("scope", "").strip()
    expected = payload.get("expected_answer", "").strip()
    c = _cfg(payload)
    buf = trace_reset()
    res = analyze_rerankers(q, idx, k_before=c["k_before"], k_after=c["k_after"],
                            threshold=c["threshold"],
                            rewrite_method=c["rewrite_method"], scope=scope,
                            trace_buf=buf)
    res["verdict"] = grade_rerankers(q, expected, res["results"])
    res["trace"] = trace_get()
    return res


@app.get("/", response_class=HTMLResponse)
def index():
    # no-store — чтобы браузер не показывал устаревшую версию страницы
    return HTMLResponse(HTML, headers={"Cache-Control": "no-store"})


HTML = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>День 23 — RAG + реранк</title>
<style>
  :root { --bg:#0f1420; --card:#1a2233; --line:#2b3651; --fg:#e6ecf5; --mut:#8ba0c0;
          --acc:#4f8cff; --good:#3ecf8e; --warn:#f4b740; --bad:#ff6b6b; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg);
         font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif; }
  header { padding:12px 20px; background:var(--card); border-bottom:1px solid var(--line);
           display:flex; gap:14px; align-items:center; flex-wrap:wrap; }
  header h1 { font-size:16px; margin:0; }
  select, input, textarea, button { font:inherit; color:var(--fg);
           background:#0e1626; border:1px solid var(--line); border-radius:8px; padding:7px 9px; }
  button { background:var(--acc); border-color:var(--acc); color:#fff; cursor:pointer; }
  button.sec { background:#233047; border-color:var(--line); }
  button:disabled { opacity:.5; cursor:wait; }
  label.fld { display:block; font-size:12px; color:var(--mut); margin:8px 0 3px; }
  .wrap { max-width:1280px; margin:0 auto; padding:16px 20px; }
  .cfg { display:flex; gap:14px; flex-wrap:wrap; align-items:flex-end;
         background:var(--card); border:1px solid var(--line); border-radius:12px;
         padding:10px 14px; margin-bottom:14px; }
  .cfg .fldbox { display:flex; flex-direction:column; }
  .cfg .fldbox label { font-size:11px; color:var(--mut); margin-bottom:2px; }
  .cfg input[type=number]{ width:70px; } .cfg input[type=range]{ width:120px; }
  .tabs { display:flex; gap:8px; margin-bottom:14px; }
  .tabs button { background:#1a2233; border:1px solid var(--line); }
  .tabs button.on { background:var(--acc); border-color:var(--acc); }
  .tab { display:none; } .tab.on { display:block; }
  textarea { width:100%; min-height:56px; resize:vertical; }
  .cols3 { display:grid; grid-template-columns:1fr 1fr 1fr; gap:12px; margin-top:14px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:13px; }
  .card h3 { margin:0 0 8px; font-size:13px; color:var(--mut); }
  .card.plus { border-color:var(--acc); }
  .ans { white-space:pre-wrap; }
  .src { border-top:1px dashed var(--line); margin-top:8px; padding-top:8px; font-size:12px; }
  .src b { color:var(--acc); } .src .txt { color:var(--mut); }
  table { width:100%; border-collapse:collapse; margin-top:12px; font-size:13px; }
  th,td { border-bottom:1px solid var(--line); padding:6px 7px; text-align:left; vertical-align:top; }
  th { color:var(--mut); font-weight:600; }
  .g-correct { color:var(--good); } .g-partial { color:var(--warn); } .g-wrong { color:var(--bad); }
  .mut { color:var(--mut); } .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
  .sum { margin-top:12px; padding:12px 14px; background:#12203a; border:1px solid var(--line); border-radius:10px; }
  .btnrow { margin-top:10px; display:flex; gap:8px; flex-wrap:wrap; }
  .details { margin-top:10px; background:#0c1322; border:1px solid var(--line); border-radius:10px; padding:12px; }
  .details pre { white-space:pre-wrap; word-break:break-word; background:#070c17; border:1px solid var(--line);
                 border-radius:8px; padding:9px; font-size:12px; overflow-x:auto; margin:6px 0; }
  .details .sub { color:var(--acc); font-weight:600; margin-top:10px; font-size:12px; }
  .details details { border:1px solid var(--line); border-radius:8px; padding:6px 10px; margin:6px 0; background:#0e1626; }
  .msg { white-space:pre-wrap; border-left:2px solid var(--line); padding-left:8px; margin:4px 0; font-size:12px; }
  .kept { border-left:3px solid var(--good); padding-left:8px; margin:4px 0; }
  .drop { border-left:3px solid var(--bad); padding-left:8px; margin:4px 0; opacity:.75; }
  .qrow { border:1px solid var(--line); border-radius:10px; padding:8px 10px; margin:8px 0; position:relative; }
  .qrow .del { position:absolute; right:8px; top:6px; padding:2px 8px; }
  .badge { font-size:12px; padding:1px 7px; border:1px solid var(--line); border-radius:20px; }
</style></head>
<body>
<header>
  <h1>🎯 День 23 — RAG + реранк/фильтр</h1>
  <div class="row">
    <label class="mut">Индекс:</label><select id="idx"></select>
    <label class="mut">k(RAG):</label><input id="k" type="number" value="5" min="1" max="15" style="width:60px">
    <span id="djs" class="mut"></span>
  </div>
</header>
<div class="wrap">
  <!-- панель настроек RAG+ -->
  <div class="cfg">
    <div class="fldbox"><label>Реранк (2-й этап)</label><select id="rerank"></select></div>
    <div class="fldbox"><label>Query rewrite</label><select id="rewrite"></select></div>
    <div class="fldbox"><label>K до фильтра</label><input id="kbefore" type="number" value="20" min="1" max="50"></div>
    <div class="fldbox"><label>K после</label><input id="kafter" type="number" value="5" min="1" max="20"></div>
    <div class="fldbox"><label>Порог отсечения: <b id="thv">0.50</b></label>
      <input id="thr" type="range" min="0" max="1" step="0.05" value="0.5" oninput="thv.textContent=(+this.value).toFixed(2)"></div>
  </div>

  <div class="tabs">
    <button class="on" data-t="ask">Запрос (3 режима)</button>
    <button data-t="rr">Анализ реранков</button>
    <button data-t="auto">Авто-анализ</button>
    <button data-t="manual">Ручной вопрос</button>
  </div>

  <!-- ЗАПРОС -->
  <div class="tab on" id="tab-ask">
    <label class="fld">Вопрос</label>
    <textarea id="q">How do biometric systems measure accuracy?</textarea>
    <label class="fld">Область поиска — глава (напр. Chapter 16) или пусто = вся книга</label>
    <input id="scope" style="width:100%" placeholder="пусто = вся книга">
    <div class="btnrow"><button onclick="doAsk()">Сравнить 3 режима</button>
      <span id="askStatus" class="mut"></span></div>
    <div class="cols3">
      <div class="card"><h3>Без RAG</h3><div id="norag" class="ans mut">—</div></div>
      <div class="card"><h3>RAG (базовый)</h3><div id="rag" class="ans mut">—</div><div id="ragsrc" class="src"></div></div>
      <div class="card plus"><h3>RAG+ (реранк/фильтр)</h3><div id="ragp" class="ans mut">—</div>
        <div id="ragpinfo" class="mut" style="font-size:12px;margin-top:6px"></div>
        <div id="ragpsrc" class="src"></div></div>
    </div>
    <div class="btnrow">
      <button class="sec" onclick="toggle('filter','ask')">🎯 RAG+ фильтр (до/после)</button>
      <button class="sec" onclick="toggle('ragdata','ask')">🔍 RAG-данные</button>
      <button class="sec" onclick="toggle('trace','ask')">🛈 LLM-запросы</button>
    </div>
    <div id="askDetails" class="details" style="display:none"></div>
  </div>

  <!-- АНАЛИЗ РЕРАНКОВ -->
  <div class="tab" id="tab-rr">
    <div class="row"><span class="mut">Один вопрос → все реранкеры на одном найденном наборе → оценка DeepSeek по корректности/полноте.
      Настройки (rewrite, K, порог) берутся из панели вверху; метод реранка тут перебирается автоматически.</span></div>
    <label class="fld">Вопрос</label><textarea id="rrq">What are FAR, FRR, and the crossover error rate in biometrics?</textarea>
    <label class="fld">Ожидаемый ответ (для оценки судьёй)</label>
    <textarea id="rrexp">FRR (Type I) false rejection; FAR (Type II) false accept; CER is where they are equal, lower is more accurate.</textarea>
    <label class="fld">Область поиска — глава или пусто = вся книга</label>
    <input id="rrscope" style="width:100%" placeholder="напр. Chapter 16 или пусто">
    <div class="btnrow"><button onclick="doRR()" id="rrBtn">▶ Проанализировать реранкеры</button>
      <span id="rrStatus" class="mut"></span></div>
    <div id="rrOut"></div>
    <div class="btnrow" id="rrBtns" style="display:none">
      <button class="sec" onclick="toggle('trace','rr')">🛈 LLM-запросы</button></div>
    <div id="rrDetails" class="details" style="display:none"></div>
  </div>

  <!-- АВТО -->
  <div class="tab" id="tab-auto">
    <div class="row"><b>Контрольные вопросы</b>
      <span class="mut">— Вопрос / Ожидаемый ответ / Область; можно менять/добавлять/удалять</span></div>
    <div id="qeditor"></div>
    <div class="btnrow">
      <button class="sec" onclick="addQ()">＋ Добавить</button>
      <button class="sec" onclick="resetQ()">↺ Сброс</button>
      <button onclick="runAuto()" id="autoBtn">▶ Прогнать (3 режима)</button>
      <span id="autoStatus" class="mut"></span>
    </div>
    <table id="autoTbl"><thead><tr><th>#</th><th>Вопрос</th>
      <th>Без RAG</th><th>RAG</th><th>RAG+</th><th>Лучший</th><th></th></tr></thead><tbody></tbody></table>
    <div id="autoSum" class="sum" style="display:none"></div>
    <div id="autoDetails" class="details" style="display:none"></div>
  </div>

  <!-- РУЧНОЙ -->
  <div class="tab" id="tab-manual">
    <label class="fld">Вопрос</label><textarea id="mq"></textarea>
    <label class="fld">Ожидаемый ответ</label><textarea id="mexp"></textarea>
    <label class="fld">Область поиска</label><input id="mscope" style="width:100%" placeholder="напр. Chapter 16 или пусто">
    <div class="btnrow"><button onclick="doManual()">Оценить (3 режима)</button>
      <span id="mStatus" class="mut"></span></div>
    <div id="mOut"></div>
    <div class="btnrow" id="mBtns" style="display:none">
      <button class="sec" onclick="toggle('filter','m')">🎯 RAG+ фильтр</button>
      <button class="sec" onclick="toggle('ragdata','m')">🔍 RAG-данные</button>
      <button class="sec" onclick="toggle('trace','m')">🛈 LLM-запросы</button>
    </div>
    <div id="mDetails" class="details" style="display:none"></div>
  </div>
</div>

<script>
const $ = s => document.querySelector(s);
const esc = s => (s==null?'':String(s)).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
const escA = s => esc(s).replace(/"/g,'&quot;');
let INDEXES=[], AUTO_Q=[], AUTO_RES=[], LAST={ask:null, m:null, rr:null}, DEF={};

async function loadIndexes(){
  const r = await (await fetch('/indexes')).json();
  INDEXES=r.indexes; DEF=r.defaults;
  $('#idx').innerHTML = INDEXES.map(i=>`<option value="${i.name}">${i.embedder} · ${i.strategy} · ${i.num_chunks}ч</option>`).join('');
  $('#rerank').innerHTML = Object.entries(r.rerank_methods).map(([k,v])=>`<option value="${k}">${v}</option>`).join('');
  $('#rewrite').innerHTML = Object.entries(r.rewrite_methods).map(([k,v])=>`<option value="${k}">${v}</option>`).join('');
  $('#rerank').value=DEF.rerank_method; $('#rewrite').value=DEF.rewrite_method;
  $('#kbefore').value=DEF.k_before; $('#kafter').value=DEF.k_after;
  $('#thr').value=DEF.threshold; $('#thv').textContent=(+DEF.threshold).toFixed(2);
  $('#djs').textContent = r.has_deepseek?'🟢 судья вкл.':'⚪ судья выкл.';
}
document.querySelectorAll('.tabs button').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('.tabs button').forEach(x=>x.classList.remove('on'));
  document.querySelectorAll('.tab').forEach(x=>x.classList.remove('on'));
  b.classList.add('on'); $('#tab-'+b.dataset.t).classList.add('on');
  if(b.dataset.t==='auto' && !AUTO_Q.length) loadQ();
});
const idx=()=>$('#idx').value, kv=()=>$('#k').value;
const cfg=()=>({k_before:$('#kbefore').value,k_after:$('#kafter').value,threshold:$('#thr').value,
                rerank_method:$('#rerank').value,rewrite_method:$('#rewrite').value});

// ---------- оценки / вердикт ----------
const clsPct=p=>p>=80?'g-correct':p>=50?'g-partial':'g-wrong';
function sc(c,f){ if(c==null&&f==null) return '<span class="mut">—</span>';
  return `<span class="${clsPct(c)}">${c}</span>·<span class="${clsPct(f)}">${f}</span>`; }
const bestRu=v=>v==='ragplus'?'🏆 RAG+':v==='rag'?'RAG':v==='norag'?'Без RAG':'➖ одинаково';

// ---------- источники / фильтр / трасса / rag-данные ----------
function srcList(src, showRerank){
  if(!src||!src.length) return '<span class="mut">—</span>';
  return src.map(s=>`<div style="margin:3px 0"><b>[${s.label}]</b> ${esc(s.citation)}
    <span class="mut">· cos ${s.score}${showRerank&&s.rerank_score!=null?' · rerank '+s.rerank_score:''}</span></div>`).join('');
}
function renderFilter(ragp){
  if(!ragp) return '<div class="mut">RAG+ не выполнялся.</div>';
  const th=ragp.threshold, scored=ragp.scored||[];
  const kept=scored.filter(s=>(s.rerank_score||0)>=th), drop=scored.filter(s=>(s.rerank_score||0)<th);
  const rw=ragp.rewrite||{};
  const line=s=>`<div class="${(s.rerank_score||0)>=th?'kept':'drop'}">rerank <b>${s.rerank_score}</b> · cos ${s.score} · ${esc(s.citation)}
     <div class="mut" style="font-size:11px">${esc((s.text||'').replace(/\s+/g,' ').slice(0,140))}…</div></div>`;
  return `<div class="sub">Query rewrite [${esc(rw.method)}]:</div><pre>${esc(rw.search_text||'—')}</pre>
    <div class="sub">Фильтр: K_before ${ragp.k_before} → K_after ${ragp.k_after} (порог ${th}, метод ${esc(ragp.rerank_method)})</div>
    <div class="sub g-correct">✔ Оставлено (${kept.length}):</div>${kept.map(line).join('')}
    <div class="sub g-wrong">✕ Отброшено (${drop.length}):</div>${drop.map(line).join('')}`;
}
function renderRagData(r){
  const rag=r.rag||{}, ragp=r.rag_plus||{};
  return `<div class="sub">RAG — источники [${(rag.sources||[]).length}]:</div>${srcList(rag.sources)}
    <div class="sub">RAG — user-промпт → LLM:</div><pre>${esc(rag.prompt||'')}</pre>
    <div class="sub">RAG+ — источники после фильтра [${(ragp.sources||[]).length}]:</div>${srcList(ragp.sources,true)}
    <div class="sub">RAG+ — user-промпт → LLM:</div><pre>${esc(ragp.prompt||'')}</pre>`;
}
function renderTrace(trace){
  if(!trace||!trace.length) return '<div class="mut">нет вызовов</div>';
  return trace.map((t,i)=>{const rq=t.request,rs=t.response;
    const msgs=(rq.body.messages||[]).map(m=>`<div class="msg"><b>${m.role}</b>:\n${esc(m.content)}</div>`).join('');
    return `<details ${i===0?'open':''}><summary>#${i+1} <b>[${t.label}]</b> ${rq.method} → ${rs.status}</summary>
      <div class="sub">Сообщения (вкл. system):</div>${msgs}
      <div class="sub">REQUEST body:</div><pre>${esc(JSON.stringify(rq.body,null,2))}</pre>
      <div class="sub">RESPONSE:</div><pre>${esc(JSON.stringify(rs.body,null,2))}</pre></details>`;}).join('');
}
function toggle(what, scope){
  const boxId={ask:'askDetails', m:'mDetails', rr:'rrDetails'}[scope];
  const box=$('#'+boxId), d=LAST[scope]; if(!d) return;
  if(box.dataset.shown===what && box.style.display!=='none'){ box.style.display='none'; box.dataset.shown=''; return; }
  box.innerHTML = what==='trace'?renderTrace(d.trace):what==='filter'?renderFilter(d.rag_plus):renderRagData(d);
  box.style.display='block'; box.dataset.shown=what;
}

// ---------- ЗАПРОС ----------
async function doAsk(){
  $('#askStatus').textContent='⏳ 3 режима…'; ['norag','rag','ragp'].forEach(i=>$('#'+i).textContent='…');
  $('#ragsrc').innerHTML=''; $('#ragpsrc').innerHTML=''; $('#ragpinfo').textContent='';
  $('#askDetails').style.display='none'; $('#askDetails').dataset.shown='';
  const r=await (await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({index:idx(),question:$('#q').value,scope:$('#scope').value,k:kv(),...cfg()})})).json();
  LAST.ask=r;
  $('#norag').textContent=r.norag||'—'; $('#norag').className='ans';
  $('#rag').textContent=r.rag?.answer||'—'; $('#rag').className='ans';
  $('#ragp').textContent=r.rag_plus?.answer||'—'; $('#ragp').className='ans';
  $('#ragsrc').innerHTML='<b>Источники:</b>'+srcList(r.rag?.sources);
  $('#ragpsrc').innerHTML='<b>Источники:</b>'+srcList(r.rag_plus?.sources,true);
  const p=r.rag_plus||{};
  $('#ragpinfo').innerHTML=`rewrite: <span class="badge">${esc(p.rewrite?.method)}</span> ·
    K ${p.k_before}→${p.k_after} · порог ${p.threshold} · ${esc(p.rerank_method)}`;
  $('#askStatus').textContent='✓ готово · вызовов LLM: '+(r.trace?.length||0);
}

// ---------- АВТО ----------
async function loadQ(){ AUTO_Q=(await (await fetch('/questions')).json()).questions.map(q=>({...q})); renderQEditor(); }
function renderQEditor(){
  $('#qeditor').innerHTML=AUTO_Q.map((q,i)=>`<div class="qrow">
    <button class="sec del" onclick="delQ(${i})">✕</button>
    <label class="fld">#${i+1} · Вопрос</label>
    <input value="${escA(q.question)}" oninput="AUTO_Q[${i}].question=this.value" style="width:100%">
    <label class="fld">Ожидаемый ответ</label>
    <input value="${escA(q.expected_answer||'')}" oninput="AUTO_Q[${i}].expected_answer=this.value" style="width:100%">
    <label class="fld">Область поиска</label>
    <input value="${escA(q.scope||'')}" oninput="AUTO_Q[${i}].scope=this.value" style="width:100%" placeholder="напр. Chapter 16">
  </div>`).join('');
}
function addQ(){ AUTO_Q.push({question:'',expected_answer:'',scope:''}); renderQEditor(); }
function delQ(i){ AUTO_Q.splice(i,1); renderQEditor(); }
function resetQ(){ loadQ(); }

async function runAuto(){
  const qs=AUTO_Q.filter(q=>q.question&&q.question.trim());
  if(!qs.length){ $('#autoStatus').textContent='нет вопросов'; return; }
  const tb=$('#autoTbl').querySelector('tbody'); tb.innerHTML=''; AUTO_RES=[];
  $('#autoBtn').disabled=true; $('#autoSum').style.display='none'; $('#autoDetails').style.display='none';
  const a={n:0,nc:0,nf:0,rc:0,rf:0,pc:0,pf:0,best:{ragplus:0,rag:0,norag:0,equal:0}};
  for(let i=0;i<qs.length;i++){
    $('#autoStatus').textContent=`⏳ ${i+1}/${qs.length}…`;
    const r=await (await fetch('/evaluate_one',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({...qs[i],index:idx(),k:kv(),...cfg()})})).json();
    AUTO_RES.push(r); const g=r.grade||{};
    if(g.best){ a.n++; a.nc+=g.norag_correct||0; a.nf+=g.norag_complete||0;
      a.rc+=g.rag_correct||0; a.rf+=g.rag_complete||0; a.pc+=g.ragplus_correct||0; a.pf+=g.ragplus_complete||0;
      if(g.best in a.best) a.best[g.best]++; }
    const tr=document.createElement('tr');
    tr.innerHTML=`<td>${i+1}</td><td>${esc(qs[i].question)}
        <div class="mut" style="font-size:11px">✔ ${esc(qs[i].expected_answer||'')}</div>
        <div class="mut" style="font-size:11px">rewrite: ${esc(r.rewrite?.method||'')} · K ${r.ragplus_meta?.k_before}→${r.ragplus_meta?.k_after}</div></td>
      <td>${sc(g.norag_correct,g.norag_complete)}</td>
      <td>${sc(g.rag_correct,g.rag_complete)}</td>
      <td>${sc(g.ragplus_correct,g.ragplus_complete)}</td>
      <td>${bestRu(g.best)}<div class="mut" style="font-size:11px">${esc(g.comment||'')}</div></td>
      <td><button class="sec" onclick="showAuto(${i},'filter')">🎯</button>
          <button class="sec" onclick="showAuto(${i},'trace')">🛈</button></td>`;
    tb.appendChild(tr);
  }
  $('#autoStatus').textContent='✓ готово'; $('#autoBtn').disabled=false;
  const n=Math.max(a.n,1), R=x=>Math.round(x/n);
  $('#autoSum').style.display='block';
  $('#autoSum').innerHTML=`<b>Среднее по ${a.n} вопросам (корректность / полнота):</b><br>
    Без RAG: <b class="${clsPct(R(a.nc))}">${R(a.nc)}%</b> / <b class="${clsPct(R(a.nf))}">${R(a.nf)}%</b> ·
    RAG: <b class="${clsPct(R(a.rc))}">${R(a.rc)}%</b> / <b class="${clsPct(R(a.rf))}">${R(a.rf)}%</b> ·
    RAG+: <b class="${clsPct(R(a.pc))}">${R(a.pc)}%</b> / <b class="${clsPct(R(a.pf))}">${R(a.pf)}%</b><br>
    Лучший режим: 🏆 RAG+ — ${a.best.ragplus} · RAG — ${a.best.rag} · Без RAG — ${a.best.norag} · ➖ — ${a.best.equal}`;
}
function showAuto(i,kind){
  const r=AUTO_RES[i], box=$('#autoDetails');
  box.innerHTML = kind==='trace'?renderTrace(r.trace)
    : renderFilter({scored:r.ragplus_scored, threshold:r.ragplus_meta?.threshold,
        k_before:r.ragplus_meta?.k_before, k_after:r.ragplus_meta?.k_after,
        rerank_method:r.ragplus_meta?.rerank_method, rewrite:r.rewrite});
  box.style.display='block';
}

// ---------- РУЧНОЙ ----------
async function doManual(){
  $('#mStatus').textContent='⏳ …'; $('#mOut').innerHTML=''; $('#mBtns').style.display='none';
  $('#mDetails').style.display='none'; $('#mDetails').dataset.shown='';
  const r=await (await fetch('/evaluate_one',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({index:idx(),k:kv(),question:$('#mq').value,expected_answer:$('#mexp').value,
      scope:$('#mscope').value,...cfg()})})).json();
  // соберём объект как для ask, чтобы переиспользовать toggle
  LAST.m={trace:r.trace,
    rag:{sources:r.rag_sources,prompt:'(см. LLM-запросы)'},
    rag_plus:{sources:r.ragplus_sources, scored:r.ragplus_scored, prompt:r.ragplus_prompt,
      threshold:r.ragplus_meta?.threshold, k_before:r.ragplus_meta?.k_before,
      k_after:r.ragplus_meta?.k_after, rerank_method:r.ragplus_meta?.rerank_method, rewrite:r.rewrite}};
  const g=r.grade||{};
  $('#mOut').innerHTML=`<div class="cols3">
    <div class="card"><h3>Без RAG · ${sc(g.norag_correct,g.norag_complete)}</h3><div class="ans">${esc(r.norag_answer||'—')}</div></div>
    <div class="card"><h3>RAG · ${sc(g.rag_correct,g.rag_complete)}</h3><div class="ans">${esc(r.rag_answer||'—')}</div></div>
    <div class="card plus"><h3>RAG+ · ${sc(g.ragplus_correct,g.ragplus_complete)}</h3><div class="ans">${esc(r.ragplus_answer||'—')}</div></div>
  </div><div class="sum">Лучший: <b>${bestRu(g.best)}</b>. ${esc(g.comment||'')} ·
    rewrite ${esc(r.rewrite?.method||'')} · K ${r.ragplus_meta?.k_before}→${r.ragplus_meta?.k_after} порог ${r.ragplus_meta?.threshold}</div>`;
  $('#mStatus').textContent='✓ готово · вызовов LLM: '+(r.trace?.length||0);
  $('#mBtns').style.display='flex';
}
// ---------- АНАЛИЗ РЕРАНКОВ ----------
const one=x=>x==null?'<span class="mut">—</span>':`<span class="${clsPct(x)}">${x}%</span>`;
function scopeBadge(scope, applied){
  if(!scope) return '<span class="mut">вся книга</span>';
  return applied ? `<span class="g-correct">🔒 ${esc(scope)}</span>`
                 : `<span class="g-partial">⚠ «${esc(scope)}» не применён → вся книга</span>`;
}
function renderRR(res){
  const rw=res.rewrite||{}, v=res.verdict||{};
  const head=`<div class="sum">Общий пул для всех реранкеров: rewrite <span class="badge">${esc(rw.method)}</span>
     «${esc((rw.search_text||'').slice(0,90))}» · K_before ${res.k_before} · порог ${res.threshold} · ${scopeBadge(res.scope,res.scope_applied)}<br>
     🧑‍⚖️ Вердикт судьи: лучший — <b>${esc(v.best||'—')}</b>. ${esc(v.comment||'')}</div>`;
  const cards=res.results.map(r=>{
    const best=v.best===r.method;
    const kept=(r.sources||[]).map(s=>`[${s.label}] rr=${s.rerank_score}`).join('  ');
    return `<div class="card ${best?'plus':''}" style="margin-top:10px">
      <h3>${best?'🏆 ':''}${esc(r.method)} — корректность ${one(r.correctness)} · полнота ${one(r.completeness)} · оставлено ${r.k_after}</h3>
      <div class="mut" style="font-size:12px">чанки: ${esc(kept)||'—'}</div>
      <details style="margin-top:6px"><summary>ответ</summary><div class="ans" style="margin-top:6px">${esc(r.answer||'—')}</div></details>
    </div>`;
  }).join('');
  return head+cards;
}
async function doRR(){
  $('#rrStatus').textContent='⏳ прогон всех реранкеров + оценка (~8–12 с)…';
  $('#rrOut').innerHTML=''; $('#rrBtns').style.display='none';
  $('#rrDetails').style.display='none'; $('#rrBtn').disabled=true;
  try {
    const resp = await fetch('/analyze_rerankers',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({index:idx(),question:$('#rrq').value,expected_answer:$('#rrexp').value,
        scope:$('#rrscope').value,k:kv(),...cfg()})});
    if(!resp.ok) throw new Error('HTTP '+resp.status+': '+(await resp.text()).slice(0,200));
    const r = await resp.json();
    if(r.error) throw new Error(r.error);
    LAST.rr=r; $('#rrOut').innerHTML=renderRR(r);
    $('#rrStatus').textContent='✓ готово · вызовов LLM: '+(r.trace?.length||0);
    $('#rrBtns').style.display='flex';
  } catch(e){
    $('#rrOut').innerHTML='<div class="sum" style="color:var(--bad)">Ошибка: '+esc(e.message)+'</div>';
    $('#rrStatus').textContent='✗ ошибка';
  } finally { $('#rrBtn').disabled=false; }
}
loadIndexes();
</script>
</body></html>"""
