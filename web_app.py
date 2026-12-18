"""Web screen for the study helper.

Run:   python agent/web_app.py
Open:  http://127.0.0.1:8765   (it also tries to open your browser)

It uses the same agents, textbooks, files, progress and notes as the terminal version
(study_rag.py), so both stay in sync. Nothing leaves your computer except the Wikipedia and
arXiv lookups the Researcher already makes.
"""

import contextlib
import datetime
import io
import os
import re
import sys
import threading
import time
import webbrowser

try:
    from flask import Flask, jsonify, request
except ImportError:
    raise SystemExit("Missing package: Flask. Run: pip install flask")

import study_rag as sr
from tools import WORKSPACE

HOST = "127.0.0.1"  # this computer only
PORT = int(os.environ.get("PORT", "8765"))  # not 5000: macOS uses that port for AirPlay
UPLOADS = WORKSPACE / "uploads"
NOTES_DIR = WORKSPACE / "notes"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 80 * 1024 * 1024
LOCK = threading.Lock()  # one model job at a time, like the terminal version

STATE = {"topic": "", "notes": "", "docs": [], "lesson": "", "question": "", "asked": [],
         "doc": None, "sec": None, "key": ""}

PAGE = r'''<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Study Buddy</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='9' fill='%23a8aeff'/%3E%3Ctext x='16' y='21' font-family='monospace' font-size='13' font-weight='700' text-anchor='middle' fill='%231b1a2f'%3E%3C/%3E%3C/text%3E%3C/svg%3E">
<style>
:root {
  --bg:#1b1a2f; --panel:#201e37; --sheet:#262441; --sheet-2:#2e2c4e; --line:#403d6b; --line-soft:#34315a;
  --text:#ebe9fb; --muted:#aaa7cf; --faint:#807da9;
  --lav:#a8aeff; --lav-ink:#1b1a2f; --mint:#9be6cb; --apricot:#ffc8a0; --rose:#ff9db0; --sun:#f4dc8f;
  --lav-bg:rgba(168,174,255,.13); --mint-bg:rgba(120,230,190,.15); --apricot-bg:rgba(255,200,160,.13); --rose-bg:rgba(255,130,160,.15);
  --mark:rgba(255,200,160,.26); --code-bg:rgba(10,8,30,.38); --dot:rgba(255,255,255,.05);
  --shadow:0 22px 44px -28px rgba(6,4,24,.7);
  --sans:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  --round:ui-rounded,"SF Pro Rounded","Hiragino Maru Gothic ProN",ui-sans-serif,system-ui,sans-serif;
  --mono:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,monospace;
  --gutter:44px;
}
:root[data-theme="light"] {
  --bg:#f1f0fa; --panel:#f8f8fe; --sheet:#ffffff; --sheet-2:#f2f1fb; --line:#cfcce9; --line-soft:#e3e1f4;
  --text:#26243f; --muted:#5c5a82; --faint:#8683ab;
  --lav:#5a5fd8; --lav-ink:#ffffff; --mint:#16856a; --apricot:#b85a23; --rose:#c23a56; --sun:#8f6f10;
  --lav-bg:rgba(90,95,216,.09); --mint-bg:rgba(22,133,106,.09); --apricot-bg:rgba(184,90,35,.09); --rose-bg:rgba(194,58,86,.08);
  --mark:rgba(255,184,120,.5); --code-bg:rgba(90,95,216,.07); --dot:rgba(38,36,63,.09);
  --shadow:0 20px 40px -30px rgba(60,50,140,.35);
}
* { box-sizing:border-box; }
html, body { height:100%; }
body { margin:0; background:var(--bg); color:var(--text); font:15px/1.65 var(--sans); -webkit-font-smoothing:antialiased;
  background-image:radial-gradient(var(--dot) 1px, transparent 1.3px); background-size:22px 22px; }
button, input, textarea { font:inherit; color:inherit; }
button { cursor:pointer; }
svg.ic { width:18px; height:18px; flex:none; fill:none; stroke:currentColor; stroke-width:1.8; stroke-linecap:round; stroke-linejoin:round; }
:focus-visible { outline:2px solid var(--lav); outline-offset:2px; border-radius:8px; }
[hidden] { display:none !important; }

.app { display:grid; grid-template-columns:262px minmax(0,1fr) 300px; height:100vh; height:100dvh; }

/* ---------- rail ---------- */
.rail { background:var(--panel); border-right:1px solid var(--line-soft); padding:20px 14px 14px; display:flex; flex-direction:column; min-height:0; overflow:auto; }
.brand { display:flex; align-items:center; gap:11px; padding:0 8px 6px; }
.mark { width:34px; height:34px; border-radius:10px; background:var(--lav); color:var(--lav-ink); display:grid; place-items:center; font:700 13px var(--mono); letter-spacing:-.04em; }
.name { font:650 18px var(--round); letter-spacing:-.01em; }
.rail-h { margin:22px 10px 6px; font-size:12.5px; color:var(--faint); }
.rail-btn { width:100%; display:flex; align-items:center; gap:11px; padding:9px 10px; border:0; background:none; border-radius:10px; color:var(--muted); text-align:left; position:relative; }
.rail-btn:hover { background:var(--sheet); color:var(--text); }
.rail-btn.on { background:var(--sheet); color:var(--text); }
.rail-btn.on::before { content:""; position:absolute; left:-14px; top:9px; bottom:9px; width:3px; border-radius:0 3px 3px 0; background:var(--lav); }
.rail-btn .t { flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.rail-btn.add { color:var(--lav); }
.badge { font:600 11.5px var(--mono); background:var(--rose-bg); color:var(--rose); border-radius:999px; padding:1px 8px; }
.rail-empty { margin:2px 10px 4px; font-size:13px; color:var(--faint); }
.rail-foot { margin-top:auto; padding:18px 8px 0; display:flex; align-items:center; justify-content:space-between; gap:8px; }
.model { font:12px var(--mono); color:var(--faint); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.model b { color:var(--mint); font-weight:600; }
.icon-btn { border:1px solid var(--line-soft); background:var(--sheet); color:var(--muted); width:34px; height:34px; border-radius:10px; display:grid; place-items:center; flex:none; }
.icon-btn:hover { color:var(--text); border-color:var(--line); }

/* ---------- stage ---------- */
.stage { display:flex; flex-direction:column; min-width:0; min-height:0; }
.tabs { display:flex; align-items:flex-end; gap:6px; padding:0 20px; height:50px; border-bottom:1px solid var(--line-soft); flex:none; }
.tab { font:12.5px var(--mono); color:var(--muted); background:none; border:1px solid transparent; border-bottom:0; border-radius:11px 11px 0 0; padding:9px 14px 8px; margin-bottom:-1px; display:flex; align-items:center; gap:8px; max-width:260px; }
.tab .t { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.tab:hover { color:var(--text); }
.tab.on { color:var(--text); background:var(--sheet); border-color:var(--line-soft); box-shadow:inset 0 2px 0 var(--lav); }
.tab svg.ic { width:15px; height:15px; }
.tabs .sp { flex:1; }
.tabs .icon-btn { margin-bottom:8px; display:none; }
.scroll { flex:1; overflow:auto; min-height:0; scroll-behavior:smooth; }
.col { max-width:790px; margin:0 auto; padding:28px 24px 36px; }

/* ---------- document sheet ---------- */
.sheet { position:relative; background:var(--sheet); border:1px solid var(--line-soft); border-radius:18px; padding:20px 28px 22px 0; box-shadow:var(--shadow); }
.sheet::before { content:""; position:absolute; left:var(--gutter); top:0; bottom:0; width:1px; background:var(--line-soft); }
.ln { display:grid; grid-template-columns:var(--gutter) minmax(0,1fr); }
.ln .g { text-align:right; padding:.42em 12px 0 0; font:12px/1.65 var(--mono); color:var(--faint); user-select:none; }
.ln .c { padding-left:20px; min-width:0; overflow-wrap:anywhere; }
.ln.p .c, .ln.li .c, .ln.num .c { padding-top:1px; padding-bottom:3px; }
.ln.h1 .c { font:650 28px/1.25 var(--round); letter-spacing:-.02em; padding:2px 0 6px 20px; }
.ln.h1 .c::before { content:"# "; font:500 .72em var(--mono); color:var(--faint); letter-spacing:0; }
.ln.h2 .c, .ln.h3 .c { font:640 18px/1.4 var(--round); padding-top:12px; padding-bottom:2px; }
.ln.h2 .c::before { content:"## "; font:500 .8em var(--mono); color:var(--faint); }
.ln.h3 .c::before { content:"### "; font:500 .8em var(--mono); color:var(--faint); }
.ln.li .c::before { content:"-"; color:var(--lav); font-family:var(--mono); margin-right:.7em; margin-left:.1em; }
.ln.num .n { font:600 .88em var(--mono); color:var(--lav); margin-right:.55em; }
.ln.cmt .c { font:12.5px/1.7 var(--mono); color:var(--faint); padding-top:10px; }
.ln.cmt.teacher .c { color:var(--lav); } .ln.cmt.researcher .c { color:var(--mint); } .ln.cmt.quizmaster .c { color:var(--apricot); }
.ln.cmt.warn .c { color:var(--rose); }
.ln.echo .c { font:14px/1.6 var(--mono); color:var(--text); padding-top:2px; padding-bottom:2px; }
.ln.echo .c::before { content:"> "; color:var(--lav); }
.ln.ask-q .c { font:14px/1.6 var(--mono); }
.ln.q .c { font:600 19px/1.5 var(--round); padding-top:2px; padding-bottom:4px; }
.ln pre { margin:6px 0 8px; padding:12px 14px; border-radius:12px; background:var(--code-bg); font:13px/1.6 var(--mono); overflow:auto; }
.ln pre code { background:none; padding:0; color:var(--text); }
code { font:.88em var(--mono); background:var(--code-bg); color:var(--mint); padding:.1em .4em; border-radius:6px; }
strong { font-weight:620; background:linear-gradient(transparent 58%, var(--mark) 58% 93%, transparent 93%); padding:0 .1em; border-radius:2px; }
.ln.enter { animation:load .5s cubic-bezier(.2,.7,.2,1) both; animation-delay:calc(var(--i) * 55ms); }
@keyframes load { from { clip-path:inset(0 100% 0 0); opacity:0; } to { clip-path:inset(0 0 0 0); opacity:1; } }

.anchor { display:block; height:0; }
.inset { margin:10px 0 6px calc(var(--gutter) + 20px); }
.srcs { display:flex; flex-wrap:wrap; gap:7px; }
.src { display:inline-flex; align-items:center; gap:7px; font-size:12.5px; line-height:1.3; color:var(--muted); text-decoration:none; border:1px solid var(--line-soft); border-radius:999px; padding:4px 11px 4px 9px; background:var(--sheet-2); max-width:100%; }
.src span { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.src svg.ic { width:14px; height:14px; color:var(--lav); }
.src.wikipedia svg.ic, .src.book svg.ic { color:var(--mint); } .src.arxiv svg.ic { color:var(--apricot); }
a.src:hover { color:var(--text); border-color:var(--line); }
details.facts summary { font:12.5px var(--mono); color:var(--faint); cursor:pointer; list-style:none; }
details.facts summary::-webkit-details-marker { display:none; }
details.facts summary::before { content:"+ "; color:var(--mint); }
details.facts[open] summary::before { content:"- "; }
details.facts ul { margin:8px 0 0; padding-left:1.1em; color:var(--muted); font-size:14px; }

.verdict { border-radius:13px; padding:12px 16px; border-left:3px solid var(--line); background:var(--sheet-2); }
.verdict.correct { border-color:var(--mint); background:var(--mint-bg); }
.verdict.partly { border-color:var(--sun); background:rgba(244,220,143,.12); }
.verdict.miss { border-color:var(--rose); background:var(--rose-bg); }
.verdict.info { border-color:var(--apricot); background:var(--apricot-bg); }
.verdict .hl { font:640 16px var(--round); display:flex; align-items:center; gap:8px; }
.verdict.correct .hl { color:var(--mint); } .verdict.partly .hl { color:var(--sun); } .verdict.miss .hl { color:var(--rose); } .verdict.info .hl { color:var(--apricot); }
.verdict .key { margin-top:4px; } .verdict .key span { color:var(--muted); }
.verdict .why { margin-top:6px; color:var(--muted); font-size:14px; white-space:pre-wrap; }
.steps { display:flex; gap:6px; margin-bottom:8px; }
.steps i { width:26px; height:5px; border-radius:3px; background:var(--line-soft); }
.steps i.now { background:var(--apricot); } .steps i.correct { background:var(--mint); } .steps i.partly { background:var(--sun); } .steps i.miss { background:var(--rose); }
.summary .score { font:650 46px/1 var(--round); letter-spacing:-.03em; }
.summary .score small { font-size:20px; color:var(--muted); font-weight:500; margin-left:4px; }
.bar { height:8px; border-radius:5px; background:var(--line-soft); overflow:hidden; margin:12px 0 10px; max-width:360px; }
.bar > i { display:block; height:100%; border-radius:5px; background:var(--lav); }
.summary ul { list-style:none; margin:12px 0 0; padding:0; }
.summary li { display:flex; gap:10px; padding:5px 0; font-size:14px; border-top:1px solid var(--line-soft); }
.summary li b { flex:none; width:58px; font:600 12.5px var(--mono); padding-top:2px; }
.summary li.correct b { color:var(--mint); } .summary li.partly b { color:var(--sun); } .summary li.miss b { color:var(--rose); }
.summary li small { display:block; color:var(--muted); font-size:13px; }

/* ---------- home, files, progress, notes ---------- */
.hello h1 { font:650 clamp(28px,4.4vw,40px)/1.15 var(--round); letter-spacing:-.025em; margin:14px 0 10px; }
.hello p.lead { color:var(--muted); font-size:16.5px; max-width:48ch; margin:0 0 22px; }
.ask-row { display:flex; gap:10px; }
.field { flex:1; min-width:0; background:var(--sheet); border:1px solid var(--line); border-radius:14px; padding:13px 16px; font-size:16px; }
.field::placeholder { color:var(--faint); }
.field:focus { outline:none; border-color:var(--lav); box-shadow:0 0 0 3px var(--lav-bg); }
.btn { border:1px solid var(--line); background:var(--sheet-2); color:var(--text); border-radius:12px; padding:9px 15px; font-weight:560; display:inline-flex; align-items:center; gap:8px; }
.btn:hover:not(:disabled) { border-color:var(--lav); }
.btn.primary { background:var(--lav); color:var(--lav-ink); border-color:transparent; font-weight:650; }
.btn.primary:hover:not(:disabled) { filter:brightness(1.07); }
.btn.ghost { background:none; }
.btn.danger { color:var(--rose); }
.btn:disabled { opacity:.5; cursor:not-allowed; }
.btn.sm { padding:5px 11px; font-size:13.5px; border-radius:10px; }
.try { margin:20px 0 0; display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
.try > span { color:var(--faint); font-size:13.5px; margin-right:4px; }
.pill { border:1px solid var(--line-soft); background:var(--sheet); color:var(--muted); border-radius:999px; padding:6px 13px; font-size:13.5px; }
.pill:hover { color:var(--text); border-color:var(--lav); }
.trio { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); margin:38px 0 0; border-top:1px solid var(--line-soft); }
.trio > div { padding:18px 18px 0 0; }
.trio > div + div { padding-left:18px; border-left:1px solid var(--line-soft); }
.trio h3 { margin:8px 0 2px; font:640 16px var(--round); }
.trio p { margin:0; color:var(--muted); font-size:14px; }
.glyph { width:34px; height:34px; border-radius:50%; display:grid; place-items:center; flex:none; }
.glyph.researcher { background:var(--mint-bg); color:var(--mint); } .glyph.teacher { background:var(--lav-bg); color:var(--lav); } .glyph.quizmaster { background:var(--apricot-bg); color:var(--apricot); }
.due-note { margin-top:26px; padding:12px 16px; border-radius:13px; background:var(--rose-bg); color:var(--text); display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; }
.head { display:flex; align-items:flex-end; justify-content:space-between; gap:14px; flex-wrap:wrap; margin:6px 0 18px; }
.head h1 { font:650 30px/1.2 var(--round); letter-spacing:-.02em; margin:0; overflow-wrap:anywhere; }
.head p { margin:4px 0 0; color:var(--muted); }
.toolbar { display:flex; flex-wrap:wrap; gap:8px; margin:0 0 16px; align-items:center; }
.list { background:var(--sheet); border:1px solid var(--line-soft); border-radius:16px; box-shadow:var(--shadow); overflow:hidden; }
.item { display:flex; align-items:center; gap:14px; padding:13px 18px; border-top:1px solid var(--line-soft); }
.item:first-child { border-top:0; }
.item .grow { flex:1; min-width:0; }
.item .ttl { font-weight:560; overflow-wrap:anywhere; }
.item .sub { font-size:13px; color:var(--muted); }
.item input[type=checkbox] { width:18px; height:18px; accent-color:var(--lav); flex:none; }
.meter { height:6px; background:var(--line-soft); border-radius:3px; margin-top:7px; max-width:260px; overflow:hidden; }
.meter i { display:block; height:100%; background:var(--mint); border-radius:3px; }
.meter i.low { background:var(--rose); } .meter i.mid { background:var(--sun); }
.tag { font:12px var(--mono); padding:2px 9px; border-radius:999px; background:var(--sheet-2); color:var(--muted); white-space:nowrap; }
.tag.now { background:var(--rose-bg); color:var(--rose); } .tag.weak { background:var(--apricot-bg); color:var(--apricot); }
.empty { padding:30px 22px; color:var(--muted); text-align:center; }
.empty b { display:block; color:var(--text); font:640 17px var(--round); margin-bottom:4px; background:none; }
.drop { border:1.5px dashed var(--line); border-radius:16px; padding:22px; text-align:center; color:var(--muted); margin-top:16px; }
.drop.over { border-color:var(--lav); background:var(--lav-bg); color:var(--text); }
.path { font:12.5px var(--mono); color:var(--faint); overflow-wrap:anywhere; }
.chips { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:16px; }
.chips .pill.on { color:var(--text); border-color:var(--lav); background:var(--lav-bg); }

/* ---------- dock ---------- */
.dock { flex:none; padding:26px 24px 18px; margin-top:-18px; position:relative; background:linear-gradient(to bottom, transparent, var(--bg) 26px); }
.dock-in { max-width:790px; margin:0 auto; }
.working { display:flex; align-items:center; gap:12px; color:var(--muted); font-size:14px; padding:6px 4px 10px; }
.dots { display:inline-flex; gap:4px; } .dots i { width:6px; height:6px; border-radius:50%; background:var(--lav); animation:blink 1.2s infinite both; } .dots i:nth-child(2){animation-delay:.18s} .dots i:nth-child(3){animation-delay:.36s}
@keyframes blink { 0%,80%,100% { opacity:.25; transform:scale(.8); } 40% { opacity:1; transform:scale(1); } }
.actions { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:10px; }
.chip { border:1px solid var(--line); background:var(--sheet); color:var(--text); border-radius:999px; padding:7px 14px; font-size:14px; font-weight:540; }
.chip:hover:not(:disabled) { border-color:var(--lav); background:var(--lav-bg); }
.chip.primary { background:var(--lav); color:var(--lav-ink); border-color:transparent; font-weight:650; }
.chip:disabled { opacity:.45; cursor:not-allowed; }
.composer { display:flex; align-items:flex-end; gap:10px; background:var(--sheet); border:1px solid var(--line); border-radius:17px; padding:8px 8px 8px 12px; box-shadow:var(--shadow); }
.composer:focus-within { border-color:var(--lav); box-shadow:0 0 0 3px var(--lav-bg); }
.mode { font:12px var(--mono); padding:5px 10px; border-radius:999px; margin-bottom:6px; flex:none; background:var(--lav-bg); color:var(--lav); }
.mode.answer { background:var(--apricot-bg); color:var(--apricot); }
.composer textarea { flex:1; min-width:0; background:none; border:0; resize:none; outline:none; padding:7px 2px; line-height:1.5; max-height:140px; font-size:15.5px; }
.composer textarea::placeholder { color:var(--faint); }
.send { width:40px; height:40px; border-radius:12px; border:0; background:var(--lav); color:var(--lav-ink); display:grid; place-items:center; flex:none; }
.send:disabled { opacity:.4; cursor:not-allowed; }

/* ---------- trace ---------- */
.trace { background:var(--panel); border-left:1px solid var(--line-soft); padding:20px 18px 14px; display:flex; flex-direction:column; min-height:0; }
.trace h2 { font:650 16px var(--round); margin:2px 0 14px; }
.agent { display:flex; align-items:center; gap:12px; padding:8px 0; }
.agent .who { flex:1; min-width:0; } .agent .who b { display:block; background:none; font-weight:620; line-height:1.3; } .agent .who span { font-size:13px; color:var(--muted); }
.agent .dot { width:9px; height:9px; border-radius:50%; background:var(--line); flex:none; }
.agent.working .dot { background:var(--mint); animation:pulse 1.3s infinite; }
@keyframes pulse { 0% { box-shadow:0 0 0 0 rgba(155,230,203,.55); } 100% { box-shadow:0 0 0 9px rgba(155,230,203,0); } }
.trace h3 { font:600 13px var(--sans); color:var(--faint); margin:20px 0 8px; }
.log { flex:1; min-height:0; overflow:auto; font:12px/1.6 var(--mono); color:var(--muted); border-top:1px solid var(--line-soft); padding-top:10px; }
.log div { margin-bottom:7px; overflow-wrap:anywhere; }
.log time { color:var(--faint); margin-right:8px; }
.log .researcher { color:var(--mint); } .log .teacher { color:var(--lav); } .log .quizmaster { color:var(--apricot); } .log .err { color:var(--rose); } .log .you { color:var(--text); }
.log .sec { color:var(--faint); margin-left:6px; }
.log-empty { color:var(--faint); }

.toast { position:fixed; left:50%; bottom:26px; transform:translateX(-50%); background:var(--sheet-2); border:1px solid var(--line); border-radius:13px; padding:11px 18px; box-shadow:var(--shadow); z-index:30; max-width:min(560px,90vw); font-size:14.5px; }
.toast.error { border-color:var(--rose); } .toast.ok { border-color:var(--mint); }
.scrim { display:none; }

/* ---------- narrower screens ---------- */
@media (max-width:1120px) {
  .app { grid-template-columns:240px minmax(0,1fr); }
  .trace { position:fixed; right:0; top:0; bottom:0; width:min(320px,88vw); z-index:25; transform:translateX(102%); transition:transform .25s; box-shadow:-20px 0 40px -20px rgba(0,0,0,.5); }
  body.trace-open .trace { transform:none; }
  .tabs .icon-btn.agents { display:grid; }
}
@media (max-width:760px) {
  .app { grid-template-columns:minmax(0,1fr); }
  .rail { position:fixed; left:0; top:0; bottom:0; width:min(290px,88vw); z-index:25; transform:translateX(-102%); transition:transform .25s; }
  body.rail-open .rail { transform:none; }
  body.rail-open .scrim, body.trace-open .scrim { display:block; position:fixed; inset:0; background:rgba(8,6,24,.55); z-index:20; }
  .tabs .icon-btn.menu { display:grid; }
  .tabs { padding:0 12px; }
  .col { padding:20px 14px 28px; }
  .dock { padding:24px 12px 12px; }
  .actions { flex-wrap:nowrap; overflow-x:auto; padding-bottom:4px; scrollbar-width:none; }
  .chip { white-space:nowrap; flex:none; }
  .sheet { padding-right:16px; --gutter:34px; }
  .inset { margin-left:calc(var(--gutter) + 14px); }
  .ln .c { padding-left:14px; }
  .ln.h1 .c { font-size:23px; padding-left:14px; }
  .trio { grid-template-columns:1fr; } .trio > div, .trio > div + div { padding:16px 0 0; border-left:0; }
  .ask-row { flex-direction:column; }
  .mode { display:none; }
}
@media (prefers-reduced-motion:reduce) {
  *, *::before, *::after { animation:none !important; transition:none !important; scroll-behavior:auto !important; }
}
</style>
</head>
<body>
<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
<symbol id="i-search" viewBox="0 0 24 24"><circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5"/></symbol>
<symbol id="i-book" viewBox="0 0 24 24"><path d="M6 4h11a1.5 1.5 0 011.5 1.5V20H7.5A1.5 1.5 0 016 18.5z"/><path d="M6 18.5A1.5 1.5 0 017.5 17h11"/></symbol>
<symbol id="i-teach" viewBox="0 0 24 24"><path d="M3.5 5.5c2.8-.9 5.6-.6 8.5 1.2 2.9-1.8 5.7-2.1 8.5-1.2v12.2c-2.8-.9-5.6-.6-8.5 1.2-2.9-1.8-5.7-2.1-8.5-1.2z"/><path d="M12 6.7v12.2"/></symbol>
<symbol id="i-quiz" viewBox="0 0 24 24"><path d="M4 5.5h16v10.5h-8l-4.5 3.5V16H4z"/><path d="M10 9.6c0-1.1.9-1.8 2-1.8s2 .7 2 1.7c0 1.3-2 1.4-2 2.8"/><path d="M12 13.9v.1"/></symbol>
<symbol id="i-file" viewBox="0 0 24 24"><path d="M6 3.5h8l4 4v13H6z"/><path d="M14 3.5v4h4"/></symbol>
<symbol id="i-upload" viewBox="0 0 24 24"><path d="M12 16V5"/><path d="M7.5 9.5L12 5l4.5 4.5"/><path d="M5 19h14"/></symbol>
<symbol id="i-chart" viewBox="0 0 24 24"><path d="M5 19V9"/><path d="M12 19V5"/><path d="M19 19v-7"/></symbol>
<symbol id="i-notes" viewBox="0 0 24 24"><path d="M6 4h12v16H6z"/><path d="M9 8.5h6M9 12h6M9 15.5h4"/></symbol>
<symbol id="i-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6L7 7M17 17l1.4 1.4M18.4 5.6L17 7M7 17l-1.4 1.4"/></symbol>
<symbol id="i-moon" viewBox="0 0 24 24"><path d="M20 14.5A8 8 0 019.5 4a8 8 0 1010.5 10.5z"/></symbol>
<symbol id="i-send" viewBox="0 0 24 24"><path d="M20 4L10 14"/><path d="M20 4l-6.5 16-3.5-6.5L3.5 10z"/></symbol>
<symbol id="i-menu" viewBox="0 0 24 24"><path d="M4 7h16M4 12h16M4 17h16"/></symbol>
<symbol id="i-pulse" viewBox="0 0 24 24"><path d="M3 12h4l2-6 4 12 2-6h6"/></symbol>
<symbol id="i-dice" viewBox="0 0 24 24"><rect x="4.5" y="4.5" width="15" height="15" rx="3.5"/><circle cx="9" cy="9" r=".9" fill="currentColor"/><circle cx="15" cy="15" r=".9" fill="currentColor"/><circle cx="12" cy="12" r=".9" fill="currentColor"/></symbol>
<symbol id="i-globe" viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"/><path d="M4 12h16M12 4c2.5 2.3 2.5 13.7 0 16M12 4c-2.5 2.3-2.5 13.7 0 16"/></symbol>
<symbol id="i-plus" viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></symbol>
<symbol id="i-pen" viewBox="0 0 24 24"><path d="M4 20l1-4L16.5 4.5a2 2 0 013 3L8 19z"/></symbol>
<symbol id="i-check" viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></symbol>
<symbol id="i-home" viewBox="0 0 24 24"><path d="M4 11l8-6.5 8 6.5V20H4z"/></symbol>
</defs></svg>

<div class="app" id="app">
  <aside class="rail" id="rail" aria-label="Menu">
    <div class="brand"><span class="mark" aria-hidden="true">&lt;/&gt;</span><span class="name">Study Buddy</span></div>
    <p class="rail-h">Learn</p>
    <button class="rail-btn" id="go-home"><svg class="ic"><use href="#i-home"/></svg><span class="t">Type a topic</span></button>
    <button class="rail-btn" id="go-random"><svg class="ic"><use href="#i-dice"/></svg><span class="t">Surprise me</span></button>
    <button class="rail-btn" id="go-books" hidden><svg class="ic"><use href="#i-book"/></svg><span class="t">From my textbooks</span></button>
    <p class="rail-h">Your files</p>
    <div id="file-list"></div>
    <button class="rail-btn add" id="go-add"><svg class="ic"><use href="#i-plus"/></svg><span class="t">Add a file</span></button>
    <input type="file" id="file-input" hidden accept=".docx,.pdf,.pptx,.txt,.md,.markdown">
    <p class="rail-h">Review</p>
    <button class="rail-btn" id="go-progress"><svg class="ic"><use href="#i-chart"/></svg><span class="t">Progress and revision</span><span class="badge" id="due-badge" hidden></span></button>
    <button class="rail-btn" id="go-notes"><svg class="ic"><use href="#i-notes"/></svg><span class="t">My notes</span></button>
    <div class="rail-foot">
      <span class="model" id="model">model <b>checking...</b></span>
      <button class="icon-btn" id="theme" aria-label="Switch between dark and light theme"><svg class="ic"><use href="#i-sun"/></svg></button>
    </div>
  </aside>

  <main class="stage">
    <header class="tabs" id="tabs"></header>
    <div class="scroll" id="scroll"><div class="col" id="view" aria-live="polite"></div></div>
    <div class="dock" id="dock"></div>
  </main>

  <aside class="trace" id="trace" aria-label="Agents">
    <h2>Your three agents</h2>
    <div id="agents"></div>
    <h3>Activity</h3>
    <div class="log" id="log" role="log"></div>
  </aside>
</div>
<div class="scrim" id="scrim"></div>
<noscript><p style="padding:24px">Study Buddy needs JavaScript. Turn it on for this page and reload.</p></noscript>

<script>
(() => {
'use strict';
const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const ic = n => `<svg class="ic" aria-hidden="true"><use href="#i-${n}"/></svg>`;
const AGENTS = {
  researcher:{name:'Researcher', role:'Finds the facts', icon:'search'},
  teacher:{name:'Teacher', role:'Explains it simply', icon:'teach'},
  quizmaster:{name:'Quizmaster', role:'Checks what stuck', icon:'quiz'}
};
const S = { view:'home', status:{docs:[], suggestions:[]}, session:null, busy:null, file:null, progress:null, notes:null, log:[], draft:'', label:0 };

/* ---------- small helpers ---------- */
function inline(s) {
  s = esc(s);
  s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^*\w])\*([^*\s][^*]*?)\*(?!\w)/g, '$1<em>$2</em>');
  return s;
}
function slug(t) { return String(t).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 26) || 'lesson'; }
function clock() { return new Date().toLocaleTimeString([], {hour12:false}); }
function toast(msg, kind) {
  const old = $('.toast'); if (old) old.remove();
  const t = document.createElement('div'); t.className = 'toast ' + (kind || ''); t.setAttribute('role', 'status'); t.textContent = msg;
  document.body.appendChild(t); setTimeout(() => t.remove(), kind === 'error' ? 7000 : 3800);
}
function log(agent, text, seconds) { S.log.push({t:clock(), agent, text, seconds}); if (S.log.length > 80) S.log.shift(); renderTrace(); }
function addTrace(list) { (list || []).forEach(e => S.log.push({t:clock(), agent:e.agent, text:e.text, seconds:e.seconds})); if (S.log.length > 80) S.log.splice(0, S.log.length - 80); }
async function api(path, body) {
  const init = body instanceof FormData ? {method:'POST', body} : body === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)};
  let res;
  try { res = await fetch(path, init); } catch (e) { throw new Error('Cannot reach the study server. Is it still running in Terminal?'); }
  let data;
  try { data = await res.json(); } catch (e) { throw new Error('The server sent something unexpected. Try again.'); }
  if (!data.ok) throw new Error(data.error || 'Something went wrong.');
  return data;
}
async function work(agents, labels, fn) {
  if (S.busy) return;
  S.busy = {agents, labels}; S.label = 0; renderDock(); renderTrace();
  const timer = setInterval(() => { S.label = (S.label + 1) % labels.length; const el = $('#work-label'); if (el) el.textContent = labels[S.label]; }, 7000);
  try { return await fn(); }
  catch (e) { toast(e.message, 'error'); S.log.push({t:clock(), agent:'err', text:e.message}); }
  finally { clearInterval(timer); S.busy = null; renderDock(); renderTrace(); }
}
function scrollEnd() { const sc = $('#scroll'); sc.scrollTo({top: sc.scrollHeight}); }

/* ---------- markdown into numbered rows (the "file" look) ---------- */
function Rows() { this.n = 0; this.html = ''; this.i = 0; }
Rows.prototype.add = function (cls, inner, enter) {
  this.n++; this.i++;
  const style = enter ? ` style="--i:${Math.min(this.i, 16)}"` : '';
  this.html += `<div class="ln ${cls}${enter ? ' enter' : ''}"${style}><span class="g">${this.n}</span><div class="c">${inner}</div></div>`;
};
Rows.prototype.raw = function (html) { this.html += html; };
function mdInto(rows, text, enter) {
  const lines = String(text || '').replace(/\r/g, '').split('\n');
  for (let k = 0; k < lines.length; k++) {
    const line = lines[k];
    if (/^\s*```/.test(line)) {
      const code = []; k++;
      while (k < lines.length && !/^\s*```/.test(lines[k])) { code.push(lines[k]); k++; }
      rows.add('code', `<pre><code>${esc(code.join('\n'))}</code></pre>`, enter); continue;
    }
    if (!line.trim()) continue;
    let m;
    if ((m = line.match(/^(#{1,3})\s+(.*)$/))) { rows.add('h' + m[1].length, inline(m[2]), enter); continue; }
    if ((m = line.match(/^\s*[-*•]\s+(.*)$/))) { rows.add('li', inline(m[1]), enter); continue; }
    if ((m = line.match(/^\s*(\d+)[.)]\s+(.*)$/))) { rows.add('num', `<span class="n">${esc(m[1])}.</span>${inline(m[2])}`, enter); continue; }
    rows.add('p', inline(line), enter);
  }
}
function srcChip(s) {
  const icon = {wikipedia:'globe', arxiv:'file', file:'file', book:'book'}[s.kind] || 'file';
  let label = String(s.name).replace(/^Wikipedia:\s*/, '').replace(/^arXiv paper:\s*/, '');
  const prefix = {wikipedia:'Wikipedia: ', arxiv:'arXiv: '}[s.kind] || '';
  const pages = s.pages && s.pages.length ? ', p. ' + s.pages.join(', ') : '';
  const inner = `${ic(icon)}<span>${esc(prefix + label + pages)}</span>`;
  return /^https?:\/\//.test(s.url || '') ? `<a class="src ${s.kind}" href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">${inner}</a>` : `<span class="src ${s.kind}">${inner}</span>`;
}
function sourcesBlock(it) {
  let h = '';
  if (it.sources && it.sources.length) h += `<div class="inset srcs">${it.sources.map(srcChip).join('')}</div>`;
  if (it.facts && it.facts.length) h += `<div class="inset"><details class="facts"><summary>researcher's notes (${it.facts.length})</summary><ul>${it.facts.map(f => `<li>${inline(f)}</li>`).join('')}</ul></details></div>`;
  return h;
}

/* ---------- the session document ---------- */
function sessionHTML(s) {
  const rows = new Rows();
  s.items.forEach((it, idx) => {
    const enter = !!it.enter;
    rows.raw(`<span class="anchor" data-i="${idx}"></span>`);
    if (it.type === 'lesson') {
      if (it.deeper) rows.add('cmt teacher', '// going deeper', false);
      else {
        rows.add('h1', esc(s.topic), enter);
        const from = !it.found ? ['warn', '// no source found, so this comes from general knowledge'] : s.doc ? ['researcher', `// from your file "${s.doc}"`] : ['researcher', '// from textbooks, Wikipedia and arXiv'];
        rows.add('cmt ' + from[0], esc(from[1]), enter);
      }
      mdInto(rows, it.text, enter);
      rows.raw(sourcesBlock(it));
    } else if (it.type === 'intro') {
      rows.add('h1', esc(s.topic), false);
      rows.add('cmt researcher', '// ask me anything about this file', false);
      rows.add('p', esc(it.text), false);
    } else if (it.type === 'ask') {
      rows.add('cmt teacher', '// you asked', false);
      rows.add('echo', esc(it.text), false);
    } else if (it.type === 'answer') {
      if (!it.found) rows.add('cmt warn', '// nothing found for this, so this is general knowledge', false);
      mdInto(rows, it.text, false);
      rows.raw(sourcesBlock(it));
    } else if (it.type === 'question') {
      rows.add('cmt quizmaster', it.round ? `// quiz round, question ${it.round.n} of ${it.round.total}` : '// quiz question', false);
      if (it.round) rows.raw(`<div class="inset steps" aria-hidden="true">${Array.from({length:it.round.total}, (_, k) => `<i class="${k + 1 < it.round.n ? (it.round.marks[k] || '') : k + 1 === it.round.n ? 'now' : ''}"></i>`).join('')}</div>`);
      rows.add('q', inline(it.text), false);
    } else if (it.type === 'you') {
      rows.add('echo', esc(it.text), false);
    } else if (it.type === 'verdict') {
      const head = {correct:'Correct!', partly:'Partly right.', miss:'Not quite.'}[it.verdict];
      rows.raw(`<div class="inset verdict ${it.verdict}"><div class="hl">${it.verdict === 'correct' ? ic('check') : ''}${esc(head)}</div>${it.key ? `<div class="key"><span>Correct answer:</span> ${inline(it.key)}</div>` : ''}${it.why ? `<div class="why">${esc(it.why)}</div>` : ''}</div>`);
    } else if (it.type === 'skipped') {
      rows.raw(`<div class="inset verdict info"><div class="hl">Skipped</div>${it.key ? `<div class="key"><span>Correct answer:</span> ${inline(it.key)}</div>` : ''}</div>`);
    } else if (it.type === 'reveal') {
      rows.raw(`<div class="inset verdict info"><div class="hl">The answer</div><div class="why">${esc(it.text)}</div></div>`);
    } else if (it.type === 'summary') {
      const list = it.results.map(r => { const v = r.score >= 1 ? 'correct' : r.score > 0 ? 'partly' : 'miss'; const w = {correct:'Right', partly:'Partly', miss:r.answer ? 'Missed' : 'Skipped'}[v];
        return `<li class="${v}"><b>${w}</b><div>${inline(r.question)}${v !== 'correct' && r.key ? `<small>Correct answer: ${inline(r.key)}</small>` : ''}</div></li>`; }).join('');
      rows.add('cmt quizmaster', '// round finished', false);
      rows.raw(`<div class="inset summary"><div class="score">${esc(+it.total.toFixed(1))}<small>/ ${it.count}</small></div><div class="bar" role="img" aria-label="${it.percent} percent"><i style="width:${it.percent}%"></i></div><div>${esc(it.message)}</div><ul>${list}</ul></div>`);
    } else if (it.type === 'saved') {
      rows.add('cmt researcher', esc('// ' + it.message), false);
      rows.raw(`<div class="inset path">${esc(it.path)}</div>`);
    }
    it.enter = false;
  });
  return `<div class="sheet">${rows.html}</div>`;
}

/* ---------- views ---------- */
function homeHTML() {
  const sug = (S.status.suggestions || []).map(t => `<button class="pill" data-topic="${esc(t)}">${esc(t)}</button>`).join('');
  const due = S.status.due > 0 ? `<div class="due-note"><span><strong>${S.status.due}</strong> ${S.status.due === 1 ? 'topic is' : 'topics are'} ready for revision.</span><button class="btn sm" id="home-revise">Start revising</button></div>` : '';
  return `<section class="hello"><h1>What are we learning today?</h1>
    <p class="lead">Type a topic, add a file of your own, or let me pick one. I explain it in plain words, then quiz you.</p>
    <form class="ask-row" id="topic-form"><input class="field" id="topic-input" type="text" autocomplete="off" placeholder="Try: gradient descent, SQL joins, p-value" aria-label="Topic"><button class="btn primary" type="submit">Teach me</button></form>
    <div class="try"><span>Or try one</span>${sug}</div>
    ${due}
    <div class="trio">${Object.keys(AGENTS).map(k => `<div><span class="glyph ${k}">${ic(AGENTS[k].icon)}</span><h3>${AGENTS[k].name}</h3><p>${{researcher:'Looks through your files, textbooks, Wikipedia and arXiv.', teacher:'Turns the facts into a short, simple lesson.', quizmaster:'Asks fresh questions and checks your answers.'}[k]}</p></div>`).join('')}</div>
  </section>`;
}
function fileHTML() {
  const f = S.file;
  const picked = f.sel.size;
  const rows = f.outline.length ? f.outline.map(o => `<div class="item"><input type="checkbox" data-sec="${o.sec}" aria-label="Select ${esc(o.title)}" ${f.sel.has(o.sec) ? 'checked' : ''}><div class="grow"><div class="ttl">${esc(o.title)}</div></div><button class="btn sm" data-teach="${o.sec}">Teach me</button></div>`).join('')
    : `<div class="empty"><b>No topics found</b>This file has no readable sections.</div>`;
  return `<div class="head"><div><h1>${esc(f.name)}</h1><p>${f.outline.length} ${f.outline.length === 1 ? 'topic' : 'topics'} found in this file.</p></div></div>
    <form class="ask-row" id="file-form" style="margin-bottom:14px"><input class="field" id="file-topic" type="text" autocomplete="off" placeholder="Look for a topic in this file" aria-label="Topic in this file"><button class="btn primary" type="submit">Teach me</button></form>
    <div class="toolbar"><button class="btn sm" id="file-ask">Ask about the whole file</button><button class="btn sm" id="file-all">${picked === f.outline.length ? 'Clear selection' : 'Select all'}</button><button class="btn sm primary" id="file-notes" ${picked ? '' : 'disabled'}>Make notes for ${picked || 'selected'} ${picked === 1 ? 'topic' : 'topics'}</button><button class="btn sm ghost danger" id="file-del">Remove file</button></div>
    <div class="list">${rows}</div>`;
}
function progressHTML() {
  const items = S.progress || [];
  const rows = items.length ? items.map(p => `<div class="item"><div class="grow"><div class="ttl">${esc(p.topic)} ${p.doc ? `<span class="tag">${esc(p.doc)}</span>` : ''}</div>
      <div class="meter" role="img" aria-label="${p.percent} percent right"><i class="${p.percent < 50 ? 'low' : p.percent < 75 ? 'mid' : ''}" style="width:${Math.max(p.percent, 3)}%"></i></div>
      <div class="sub">${p.percent}% right from ${p.asked} ${p.asked === 1 ? 'answer' : 'answers'}</div></div>
      ${p.weak ? '<span class="tag weak">weak</span>' : ''}<span class="tag ${p.overdue ? 'now' : ''}">${esc(p.due)}</span><button class="btn sm" data-revise="${esc(p.key)}">Revise</button></div>`).join('')
    : `<div class="empty"><b>Nothing to revise yet</b>Answer a few quiz questions and your topics will show up here, with the shakiest ones first.</div>`;
  return `<div class="head"><div><h1>Progress and revision</h1><p>Topics you got wrong come back sooner. Ones you know come back later.</p></div></div><div class="list">${rows}</div>`;
}
function notesHTML() {
  const n = S.notes;
  if (!n || !n.files.length) return `<div class="head"><div><h1>My notes</h1></div></div><div class="list"><div class="empty"><b>No notes yet</b>Use "Save notes" after a lesson, or "Make notes" on a file. They are saved as files on your computer.</div></div>`;
  const chips = n.files.map(f => `<button class="pill ${f.name === n.current ? 'on' : ''}" data-note="${esc(f.name)}">${esc(f.name)}</button>`).join('');
  const rows = new Rows(); mdInto(rows, n.text || '', false);
  return `<div class="head"><div><h1>My notes</h1><p class="path">${esc(n.path || n.folder)}</p></div></div><div class="chips">${chips}</div><div class="sheet">${rows.html || '<div class="empty">This file is empty.</div>'}</div>`;
}
function renderView() {
  const v = $('#view'); const keepScroll = S.view === 'session';
  if (S.view === 'home') v.innerHTML = homeHTML();
  else if (S.view === 'session' && S.session) v.innerHTML = sessionHTML(S.session);
  else if (S.view === 'file' && S.file) v.innerHTML = fileHTML();
  else if (S.view === 'progress') v.innerHTML = progressHTML();
  else if (S.view === 'notes') v.innerHTML = notesHTML();
  const last = S.session && S.session.items[S.session.items.length - 1];
  if (S.view === 'session' && last && (last.type === 'lesson' || last.type === 'answer' || last.type === 'summary')) {
    const a = v.querySelector(`.anchor[data-i="${S.session.items.length - 1}"]`), sc = $('#scroll');
    sc.scrollTo({top: a ? a.getBoundingClientRect().top - sc.getBoundingClientRect().top + sc.scrollTop - 14 : 0});
  } else if (keepScroll) scrollEnd(); else $('#scroll').scrollTo({top:0});
  bindView();
}

/* ---------- chrome: tabs, rail, dock, trace ---------- */
function renderTabs() {
  const tabs = [];
  const label = {home:'home.md', file:S.file ? S.file.name : 'file', progress:'revision.md', notes:'notes.md'};
  if (S.session) tabs.push({view:'session', text:slug(S.session.topic) + '.md', icon:'file'});
  if (S.view !== 'session' || !S.session) tabs.push({view:S.view, text:label[S.view] || 'home.md', icon:S.view === 'home' ? 'home' : S.view === 'progress' ? 'chart' : S.view === 'notes' ? 'notes' : 'file'});
  $('#tabs').innerHTML = `<button class="icon-btn menu" id="open-menu" aria-label="Open menu">${ic('menu')}</button>` +
    tabs.map(t => `<button class="tab ${t.view === S.view ? 'on' : ''}" data-view="${t.view}">${ic(t.icon)}<span class="t">${esc(t.text)}</span></button>`).join('') +
    `<span class="sp"></span><button class="icon-btn agents" id="open-agents" aria-label="Show agents">${ic('pulse')}</button>`;
  $('#tabs').querySelectorAll('.tab').forEach(b => b.onclick = () => { S.view = b.dataset.view; render(); });
  $('#open-menu').onclick = () => document.body.classList.toggle('rail-open');
  $('#open-agents').onclick = () => document.body.classList.toggle('trace-open');
}
function renderRail() {
  const docs = S.status.docs || [];
  $('#file-list').innerHTML = docs.length ? docs.map(d => `<button class="rail-btn ${S.view === 'file' && S.file && S.file.name === d ? 'on' : ''}" data-doc="${esc(d)}">${ic('file')}<span class="t">${esc(d)}</span></button>`).join('') : '<p class="rail-empty">Nothing added yet.</p>';
  $('#file-list').querySelectorAll('[data-doc]').forEach(b => b.onclick = () => openFile(b.dataset.doc));
  const on = {home:'go-home', progress:'go-progress', notes:'go-notes'}[S.view];
  ['go-home', 'go-progress', 'go-notes'].forEach(id => $('#' + id).classList.toggle('on', id === on));
  $('#go-books').hidden = !S.status.books;
  const badge = $('#due-badge'); badge.hidden = !(S.status.due > 0); badge.textContent = S.status.due || '';
  $('#model').innerHTML = `model <b>${esc(S.status.model || '...')}</b>`;
  $('#theme').innerHTML = ic(document.documentElement.dataset.theme === 'dark' ? 'sun' : 'moon');
}
function renderTrace() {
  const busyAgents = S.busy ? S.busy.agents : [];
  $('#agents').innerHTML = Object.keys(AGENTS).map(k => `<div class="agent ${busyAgents.includes(k) ? 'working' : ''}"><span class="glyph ${k}">${ic(AGENTS[k].icon)}</span><div class="who"><b>${AGENTS[k].name}</b><span>${busyAgents.includes(k) ? 'Working on it...' : AGENTS[k].role}</span></div><span class="dot" aria-hidden="true"></span></div>`).join('');
  const lg = $('#log');
  lg.innerHTML = S.log.length ? S.log.map(e => `<div><time>${e.t}</time><span class="${esc(e.agent)}">${esc(e.agent === 'err' ? 'error' : e.agent === 'you' ? 'you' : e.agent)}</span> ${esc(e.text)}${e.seconds != null ? `<span class="sec">${e.seconds}s</span>` : ''}</div>`).join('') : '<div class="log-empty">Nothing yet. Start a lesson and each step shows up here.</div>';
  lg.scrollTop = lg.scrollHeight;
}
function dockActions(s) {
  const b = (id, text, primary) => `<button class="chip ${primary ? 'primary' : ''}" data-act="${id}" ${S.busy ? 'disabled' : ''}>${esc(text)}</button>`;
  if (s.mode === 'answer') return b('skip', 'Skip this one') + b('reveal', 'Show the answer');
  if (s.next === 'next') return b('next', 'Next question', true);
  if (s.next === 'finish') return b('finish', 'See my score', true);
  if (!s.hasLesson) return b('notes-file', 'Make notes from this file');
  return b('deeper', 'Go deeper') + b('quiz', 'Quiz me') + b('round', 'Quiz round of 5') + b('save', 'Save notes') + b('new', 'New topic');
}
function renderDock() {
  const dock = $('#dock'); const s = S.session;
  const old = $('#composer-input'); if (old) S.draft = old.value;
  const show = S.view === 'session' && s;
  let h = '<div class="dock-in">';
  if (S.busy) h += `<div class="working" role="status"><span class="dots" aria-hidden="true"><i></i><i></i><i></i></span><span id="work-label">${esc(S.busy.labels[S.label] || S.busy.labels[0])}</span></div>`;
  if (show) {
    const locked = !!S.busy || !!s.next;
    const ph = s.mode === 'answer' ? 'Type your answer' : s.next ? 'Choose what to do next above' : s.hasLesson ? `Ask anything about ${s.topic}` : `Ask anything about ${s.topic}`;
    h += `<div class="actions">${dockActions(s)}</div>
      <form class="composer" id="composer"><span class="mode ${s.mode}">${s.mode === 'answer' ? 'answer' : 'ask'}</span>
      <textarea id="composer-input" rows="1" placeholder="${esc(ph)}" aria-label="${s.mode === 'answer' ? 'Your answer' : 'Your question'}" ${locked ? 'disabled' : ''}></textarea>
      <button class="send" type="submit" aria-label="Send" ${locked ? 'disabled' : ''}>${ic('send')}</button></form>`;
  }
  dock.innerHTML = h + '</div>';
  dock.style.display = (show || S.busy) ? '' : 'none';
  if (show) bindDock();
}
function render() {
  document.body.classList.remove('rail-open', 'trace-open');
  renderTabs(); renderRail(); renderView(); renderDock(); renderTrace();
}

/* ---------- binding ---------- */
function bindView() {
  const q = s => $(s, $('#view'));
  const tf = q('#topic-form');
  if (tf) { tf.onsubmit = e => { e.preventDefault(); const v = q('#topic-input').value.trim(); if (v) startLesson({kind:'topic', topic:v}); }; q('#topic-input').focus({preventScroll:true}); }
  $('#view').querySelectorAll('[data-topic]').forEach(b => b.onclick = () => startLesson({kind:'topic', topic:b.dataset.topic}));
  const hr = q('#home-revise'); if (hr) hr.onclick = openProgress;
  const ff = q('#file-form');
  if (ff) ff.onsubmit = e => { e.preventDefault(); const v = q('#file-topic').value.trim(); if (v) startLesson({kind:'topic', topic:v, doc:S.file.name}); };
  $('#view').querySelectorAll('[data-teach]').forEach(b => b.onclick = () => { const sec = +b.dataset.teach; const o = S.file.outline.find(x => x.sec === sec); startLesson({kind:'topic', topic:o.title, doc:S.file.name, sec}); });
  $('#view').querySelectorAll('[data-sec]').forEach(c => c.onchange = () => { const sec = +c.dataset.sec; c.checked ? S.file.sel.add(sec) : S.file.sel.delete(sec); const y = $('#scroll').scrollTop; renderView(); $('#scroll').scrollTop = y; });
  const fa = q('#file-ask'); if (fa) fa.onclick = askWholeFile;
  const fall = q('#file-all'); if (fall) fall.onclick = () => { const f = S.file; if (f.sel.size === f.outline.length) f.sel.clear(); else f.outline.forEach(o => f.sel.add(o.sec)); renderView(); };
  const fn = q('#file-notes'); if (fn) fn.onclick = makeNotes;
  const fd = q('#file-del'); if (fd) fd.onclick = removeFile;
  $('#view').querySelectorAll('[data-revise]').forEach(b => b.onclick = () => revise(b.dataset.revise));
  $('#view').querySelectorAll('[data-note]').forEach(b => b.onclick = () => openNotes(b.dataset.note));
}
function bindDock() {
  const s = S.session;
  const input = $('#composer-input');
  input.value = S.draft || '';
  const fit = () => { input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 140) + 'px'; };
  input.oninput = fit; fit();
  input.onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); $('#composer').requestSubmit(); } };
  $('#composer').onsubmit = e => {
    e.preventDefault(); const v = input.value.trim(); if (!v || S.busy) return;
    input.value = ''; S.draft = ''; fit();
    s.mode === 'answer' ? sendAnswer(v) : sendQuestion(v);
  };
  $('#dock').querySelectorAll('[data-act]').forEach(b => b.onclick = () => ({deeper, quiz:() => quizNext(false), round:startRound, save:saveNote, new:() => { S.view = 'home'; render(); },
    skip:skipQuestion, reveal:revealAnswer, next:nextInRound, finish:finishRound, 'notes-file':() => { openFile(s.doc || s.topic); }})[b.dataset.act]());
  if (!S.busy && !input.disabled && window.innerWidth > 760) input.focus({preventScroll:true});
}

/* ---------- actions ---------- */
async function refreshStatus() { try { S.status = await api('/api/status'); } catch (e) {} renderRail(); }
function newSession(r) { return {topic:r.topic, doc:r.doc || null, sec:r.sec == null ? null : r.sec, items:[{type:'lesson', text:r.lesson, sources:r.sources, facts:r.facts, found:r.found, enter:true}], mode:'ask', hasLesson:true, round:null, next:null}; }
async function startLesson(payload) {
  await work(['researcher', 'teacher'], ['Researcher is looking things up...', 'Teacher is writing your lesson...', 'Still working. The first lesson can take a minute while the model warms up.'], async () => {
    const r = await api('/api/lesson', payload);
    S.session = newSession(r); S.view = 'session'; addTrace(r.trace); S.draft = ''; render(); refreshStatus();
  });
}
async function deeper() {
  await work(['researcher', 'teacher'], ['Researcher is reading more...', 'Teacher is adding new details...'], async () => {
    const r = await api('/api/deeper', {});
    S.session.items.push({type:'lesson', deeper:true, text:r.lesson, sources:r.sources, facts:r.facts, found:true, enter:true});
    addTrace(r.trace); render();
  });
}
async function sendQuestion(text) {
  const s = S.session; const echo = {type:'ask', text}; s.items.push(echo); log('you', text); renderView();
  await work(['researcher', 'teacher'], ['Researcher is searching...', 'Teacher is answering...'], async () => {
    try {
      const r = await api('/api/ask', {question:text});
      s.items.push({type:'answer', text:r.answer, sources:r.sources, found:r.found}); addTrace(r.trace); render();
    } catch (e) { s.items.splice(s.items.indexOf(echo), 2); S.draft = text; render(); throw e; }
  });
}
async function quizNext() {
  await work(['quizmaster'], ['Quizmaster is writing a question...'], async () => {
    const s = S.session; const r = await api('/api/quiz/next', {});
    const round = s.round ? {n:s.round.n, total:s.round.total, marks:s.round.results.map(x => x.score >= 1 ? 'correct' : x.score > 0 ? 'partly' : 'miss')} : null;
    s.items.push({type:'question', text:r.question, round}); s.mode = 'answer'; s.next = null; s.currentQuestion = r.question; addTrace(r.trace); render();
  });
}
async function sendAnswer(text) {
  const s = S.session; s.items.push({type:'you', text}); log('you', text); renderView();
  await work(['quizmaster'], ['Quizmaster is checking your answer...'], async () => {
    try {
      const r = await api('/api/quiz/answer', {answer:text});
      s.items.push({type:'verdict', verdict:r.verdict, key:r.key, why:r.why}); s.mode = 'ask'; addTrace(r.trace);
      if (s.round) { s.round.results.push({question:s.currentQuestion, answer:text, score:r.score, key:r.key}); s.next = s.round.n < s.round.total ? 'next' : 'finish'; }
      refreshStatus(); render();
    } catch (e) { s.items.pop(); S.draft = text; render(); throw e; }
  });
}
async function skipQuestion() {
  const s = S.session;
  await work(['quizmaster'], ['One moment...'], async () => {
    const r = await api('/api/quiz/skip', {});
    s.items.push({type:'skipped', key:r.key}); s.mode = 'ask';
    if (s.round) { s.round.results.push({question:s.currentQuestion, answer:'', score:0, key:r.key}); s.next = s.round.n < s.round.total ? 'next' : 'finish'; }
    render();
  });
}
async function revealAnswer() {
  await work(['quizmaster'], ['Quizmaster is looking up the answer...'], async () => {
    const r = await api('/api/quiz/reveal', {}); S.session.items.push({type:'reveal', text:r.text}); render();
  });
}
function startRound() { const s = S.session; s.round = {n:1, total:5, results:[]}; s.next = null; quizNext(); }
function nextInRound() { const s = S.session; s.round.n++; s.next = null; quizNext(); }
async function finishRound() {
  const s = S.session;
  await work(['quizmaster'], ['Adding up your score...'], async () => {
    const r = await api('/api/round/finish', {results:s.round.results});
    s.items.push({type:'summary', total:r.total, count:r.count, percent:r.percent, message:r.message, results:s.round.results});
    s.round = null; s.next = null; log('quizmaster', `Round finished: ${r.total} of ${r.count}`); refreshStatus(); render();
  });
}
async function saveNote() {
  await work(['researcher'], ['Saving your notes...'], async () => {
    const r = await api('/api/note/save', {}); S.session.items.push({type:'saved', message:r.message, path:r.path}); toast('Notes saved.', 'ok'); log('researcher', r.message); render();
  });
}

/* ---------- files, progress, notes ---------- */
async function openFile(name) {
  try { const r = await api('/api/doc/outline?name=' + encodeURIComponent(name)); S.file = {name:r.name, outline:r.outline, sel:new Set()}; S.view = 'file'; render(); }
  catch (e) { toast(e.message, 'error'); }
}
async function askWholeFile() {
  try {
    await api('/api/context', {doc:S.file.name});
    S.session = {topic:S.file.name, doc:S.file.name, sec:null, items:[{type:'intro', text:'I will look only in this file first, and use Wikipedia if the answer is not in it.'}], mode:'ask', hasLesson:false, round:null, next:null};
    S.view = 'session'; S.draft = ''; render();
  } catch (e) { toast(e.message, 'error'); }
}
async function makeNotes() {
  const f = S.file; const secs = [...f.sel];
  await work(['researcher'], ['Researcher is writing your notes...'], async () => {
    const r = await api('/api/doc/notes', {doc:f.name, secs});
    log('researcher', `Wrote notes for ${r.written.length} topic(s).`); toast(`Notes saved to ${r.file}`, 'ok');
    f.sel.clear(); await openNotes(r.file);
  });
}
async function removeFile() {
  const name = S.file.name; if (!confirm(`Remove "${name}" from Study Buddy? Your original file is not touched.`)) return;
  try { const r = await api('/api/doc/delete', {name}); S.status.docs = r.docs; if (S.session && S.session.doc === name) S.session = null; S.file = null; S.view = 'home'; toast('File removed.', 'ok'); refreshStatus(); render(); }
  catch (e) { toast(e.message, 'error'); }
}
async function uploadFile(file) {
  if (!file) return;
  await work(['researcher'], [`Reading ${file.name}. Big files can take a few minutes.`, 'Still indexing. Hang on.'], async () => {
    const fd = new FormData(); fd.append('file', file);
    const r = await api('/api/upload', fd); S.status.docs = r.docs; log('researcher', `Loaded "${r.name}".`); await openFile(r.name); refreshStatus();
  });
}
async function openProgress() { try { const r = await api('/api/progress'); S.progress = r.items; S.view = 'progress'; render(); } catch (e) { toast(e.message, 'error'); } }
async function revise(key) {
  await work(['researcher', 'teacher'], ['Researcher is refreshing the topic...', 'Teacher is writing a short refresher...'], async () => {
    const r = await api('/api/revise', {key}); S.session = newSession(r); S.view = 'session'; addTrace(r.trace); render(); refreshStatus();
  });
  if (S.session && S.view === 'session') startRound();
}
async function openNotes(name) {
  try {
    const list = await api('/api/notes');
    const current = name || (list.files[0] && list.files[0].name);
    let text = '', path = '';
    if (current) { const one = await api('/api/notes/' + encodeURIComponent(current)); text = one.text; path = one.path; }
    S.notes = {files:list.files, folder:list.folder, current, text, path}; S.view = 'notes'; render();
  } catch (e) { toast(e.message, 'error'); }
}

/* ---------- rail wiring ---------- */
$('#go-home').onclick = () => { S.view = 'home'; render(); };
$('#go-random').onclick = () => startLesson({kind:'random'});
$('#go-books').onclick = () => startLesson({kind:'random_book'});
$('#go-progress').onclick = openProgress;
$('#go-notes').onclick = () => openNotes();
$('#go-add').onclick = () => $('#file-input').click();
$('#file-input').onchange = e => { const f = e.target.files[0]; e.target.value = ''; uploadFile(f); };
$('#scrim').onclick = () => document.body.classList.remove('rail-open', 'trace-open');
$('#theme').onclick = () => {
  const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = next; try { localStorage.setItem('sb-theme', next); } catch (e) {} renderRail();
};
['dragover', 'dragenter'].forEach(ev => window.addEventListener(ev, e => { e.preventDefault(); }));
window.addEventListener('drop', e => { e.preventDefault(); const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]; if (f) uploadFile(f); });

/* ---------- start ---------- */
(function init() {
  let theme = null; try { theme = localStorage.getItem('sb-theme'); } catch (e) {}
  if (theme !== 'light' && theme !== 'dark') theme = 'dark';
  document.documentElement.dataset.theme = theme;
  api('/api/status').then(s => { S.status = s; render(); }).catch(e => { render(); toast(e.message, 'error'); });
  render();
})();
})();
</script>
</body>
</html>
'''


# ---------------------------------------------------------------- safety: this computer only

@app.before_request
def only_this_computer():
    allowed = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
    if request.host not in allowed:
        return jsonify(ok=False, error="This page only works from your own computer."), 403
    origin = request.headers.get("Origin")
    if origin and origin.split("://", 1)[-1] not in allowed:
        return jsonify(ok=False, error="Blocked a request from another website."), 403


@app.errorhandler(Exception)
def any_error(exc):
    code = getattr(exc, "code", 500)
    if not isinstance(code, int):
        code = 500
    if code == 413:
        return jsonify(ok=False, error="That file is too big (limit 80 MB)."), 413
    return jsonify(ok=False, error=sr.explain_error(exc)), code


# ---------------------------------------------------------------- helpers

def step(fn, *args):
    """Run one piece of study_rag while catching what it prints (for example 'could not reach arXiv').
    Returns (result, messages)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn(*args)
    messages = []
    for line in buf.getvalue().splitlines():
        line = re.sub(r"^\w+>\s*", "", line.strip()).strip("() ")
        if line:
            messages.append(line)
    return result, messages


def sources_of(docs):
    out, seen = [], {}
    for d in docs or []:
        m = d.metadata
        name = m.get("book", "source")
        if name.startswith("Wikipedia:"):
            kind = "wikipedia"
        elif name.startswith("arXiv"):
            kind = "arxiv"
        elif m.get("doc"):
            kind = "file"
        else:
            kind = "book"
        if name in seen:
            if m.get("page") is not None:
                seen[name]["pages"].append(m["page"])
            continue
        item = {"name": name, "url": m.get("url"), "kind": kind,
                "pages": [m["page"]] if m.get("page") is not None else []}
        seen[name] = item
        out.append(item)
    for item in out:
        item["pages"] = sorted(set(item["pages"]))
    return out


def bullets_of(notes):
    return [re.sub(r"^[-*•]\s*", "", l.strip()) for l in (notes or "").splitlines() if l.strip()]


def where_text(doc):
    return "your file" if doc else "your textbooks, Wikipedia and arXiv"


def do_lesson(topic, doc=None, sec=None):
    """Researcher, then Teacher. Returns the JSON for the page."""
    started = time.time()
    found, notes_a = step(sr.research, topic, 4, False, True, doc, sec)
    notes, docs = found
    researched = time.time()
    lesson, notes_b = step(sr.teach_lesson, topic, notes)
    done = time.time()
    STATE.update(topic=topic, notes=notes, docs=docs, lesson=lesson, question="", asked=[], key="",
                 doc=doc, sec=sec)
    trace = [{"agent": "researcher", "text": f"Looked in {where_text(doc)} and kept {len(sources_of(docs))} source(s).",
              "seconds": round(researched - started, 1)}]
    if not notes:
        trace.append({"agent": "researcher", "text": "Found nothing usable, so the lesson uses general knowledge."})
    trace += [{"agent": "researcher", "text": m} for m in notes_a + notes_b]
    trace.append({"agent": "teacher", "text": "Explained it in simple words.", "seconds": round(done - researched, 1)})
    return {"ok": True, "topic": topic, "doc": doc, "sec": sec, "lesson": lesson,
            "sources": sources_of(docs), "facts": bullets_of(notes), "found": bool(notes), "trace": trace}


def notes_path_text(doc):
    return str(sr.notes_file(doc)) if doc else str(WORKSPACE / "study_notes.md")


# ---------------------------------------------------------------- pages and status

@app.get("/")
def home():
    return PAGE


@app.get("/favicon.ico")
def favicon():
    return "", 204


@app.get("/api/status")
def status():
    try:
        books = bool(sr.has_books())
    except Exception:
        books = False
    try:
        docs = sr.list_documents()
    except Exception:
        docs = []
    data = sr.load_progress()
    pool = sr.random.sample(sr.TECH_TOPICS, 6)
    return jsonify(ok=True, model=sr.CHAT_MODEL, books=books, docs=docs, due=sr.count_due(data),
                   tracked=len(data), suggestions=pool, session=STATE["topic"] or None)


# ---------------------------------------------------------------- learning

@app.post("/api/lesson")
def api_lesson():
    data = request.get_json(force=True)
    kind = data.get("kind", "topic")
    doc = data.get("doc") or None
    sec = data.get("sec")
    with LOCK:
        topic = (data.get("topic") or "").strip()
        if kind == "random":
            topic = sr.random_tech_topic()
        elif kind == "random_book":
            topic = sr.random_topic()
            if not topic:
                return jsonify(ok=False, error="Could not pick a topic from your textbooks. Type one instead.")
        if not topic:
            return jsonify(ok=False, error="Type a topic first.")
        return jsonify(do_lesson(topic, doc, sec))


@app.post("/api/context")
def api_context():
    """Ask questions about a whole file, without a lesson."""
    doc = (request.get_json(force=True).get("doc") or "").strip()
    if doc not in sr.list_documents():
        return jsonify(ok=False, error="That file is not loaded.")
    STATE.update(topic=doc, notes="", docs=[], lesson="", question="", asked=[], key="", doc=doc, sec=None)
    return jsonify(ok=True, topic=doc)


@app.post("/api/deeper")
def api_deeper():
    if not STATE["topic"] or not STATE["lesson"]:
        return jsonify(ok=False, error="Start a lesson first.")
    with LOCK:
        started = time.time()
        found, msgs_a = step(sr.research, STATE["topic"], 8, True, True, STATE["doc"], STATE["sec"])
        notes, docs = found
        if not notes:
            notes, docs = STATE["notes"], STATE["docs"]
        researched = time.time()
        lesson, msgs_b = step(sr.teach_lesson, STATE["topic"], notes, True, STATE["lesson"])
        STATE.update(notes=notes, docs=docs, lesson=lesson)
        trace = [{"agent": "researcher", "text": "Read more, adding Wikipedia and arXiv.", "seconds": round(researched - started, 1)}]
        trace += [{"agent": "researcher", "text": m} for m in msgs_a + msgs_b]
        trace.append({"agent": "teacher", "text": "Added new details.", "seconds": round(time.time() - researched, 1)})
        return jsonify(ok=True, topic=STATE["topic"], lesson=lesson, sources=sources_of(docs),
                       facts=bullets_of(notes), trace=trace)


@app.post("/api/ask")
def api_ask():
    question = (request.get_json(force=True).get("question") or "").strip()
    if not STATE["topic"]:
        return jsonify(ok=False, error="Pick a topic first.")
    if not question:
        return jsonify(ok=False, error="Type a question first.")
    with LOCK:
        started = time.time()
        found, msgs_a = step(sr.research, f"{STATE['topic']} {question}", 4, False, False, STATE["doc"], None)
        notes, docs = found
        researched = time.time()
        text, msgs_b = step(sr.teach_answer, STATE["topic"], STATE["lesson"], question, notes)
        sr.log_entry(STATE, f"### Q&A: {STATE['topic']}\n**You asked:** {question}\n\n**Answer:** {text}"
                            + (f"\n\n{sr.sources_line(docs)}" if docs else ""))
        trace = [{"agent": "researcher", "text": "Searched for the answer." if notes else "Found nothing for this question.",
                  "seconds": round(researched - started, 1)}]
        trace += [{"agent": "researcher", "text": m} for m in msgs_a + msgs_b]
        trace.append({"agent": "teacher", "text": "Answered your question.", "seconds": round(time.time() - researched, 1)})
        return jsonify(ok=True, question=question, answer=text, sources=sources_of(docs), found=bool(notes),
                       trace=trace)


@app.post("/api/quiz/next")
def api_quiz_next():
    if not STATE["topic"] or not STATE["lesson"]:
        return jsonify(ok=False, error="Start a lesson first, then I can quiz you on it.")
    with LOCK:
        started = time.time()
        question, msgs = step(sr.new_question, STATE)
        if not question:
            return jsonify(ok=False, error="I could not write a question. Try again.")
        STATE["question"] = question
        STATE["asked"].append(question)
        return jsonify(ok=True, question=question,
                       trace=[{"agent": "quizmaster", "text": "Wrote a new question.", "seconds": round(time.time() - started, 1)}])


@app.post("/api/quiz/answer")
def api_quiz_answer():
    answer = (request.get_json(force=True).get("answer") or "").strip()
    if not STATE["question"]:
        return jsonify(ok=False, error="There is no question to answer yet.")
    if not answer:
        return jsonify(ok=False, error="Type an answer first, or skip the question.")
    with LOCK:
        started = time.time()
        text, msgs = step(sr.grade, STATE, answer)
        score = sr.verdict_score(text)
        sr.record_result(STATE, score)
        lines = text.splitlines()
        key = STATE.get("key", "")
        why = "\n".join(lines[2:] if key else lines[1:]).strip()
        sr.log_entry(STATE, f"### Quiz: {STATE['topic']}\n**Question:** {STATE['question']}\n\n"
                            f"**Your answer:** {answer}\n\n**Quizmaster:** {text}")
        return jsonify(ok=True, score=score, verdict="correct" if score >= 1 else "partly" if score > 0 else "miss",
                       headline=lines[0] if lines else "", key=key, why=why,
                       trace=[{"agent": "quizmaster", "text": "Checked your answer.", "seconds": round(time.time() - started, 1)}])


@app.post("/api/quiz/skip")
def api_quiz_skip():
    if not STATE["question"]:
        return jsonify(ok=False, error="There is no question yet.")
    return jsonify(ok=True, key=STATE.get("key", ""))


@app.post("/api/quiz/reveal")
def api_quiz_reveal():
    if not STATE["question"]:
        return jsonify(ok=False, error="There is no question yet.")
    with LOCK:
        text, msgs = step(sr.reveal, STATE)
        sr.log_entry(STATE, f"### Quiz: {STATE['topic']}\n**Question:** {STATE['question']}\n\n**Quizmaster:** {text}")
        return jsonify(ok=True, text=text, key=STATE.get("key", ""))


@app.post("/api/round/finish")
def api_round_finish():
    results = request.get_json(force=True).get("results") or []
    if not results:
        return jsonify(ok=False, error="No answers to score.")
    total = sum(float(r.get("score", 0)) for r in results)
    percent = round(100 * total / len(results))
    if percent >= 80:
        message = "Strong round. Try going deeper, or pick a new topic."
    elif percent >= 50:
        message = "Getting there. It will come back for review soon."
    else:
        message = "This topic needs another pass. It is in your revision list."
    record = [f"### Quiz round: {STATE['topic']} ({datetime.date.today().isoformat()})",
              f"Score: {total:g} / {len(results)} ({percent}%)", ""]
    for r in results:
        score = float(r.get("score", 0))
        label = "Right" if score >= 1 else "Partly" if score > 0 else "Missed"
        record.append(f"- {label}: {r.get('question', '')}")
        if r.get("answer"):
            record.append(f"  - Your answer: {r['answer']}")
        if score < 1 and r.get("key"):
            record.append(f"  - Correct answer: {r['key']}")
    sr.log_entry(STATE, "\n".join(record))
    return jsonify(ok=True, total=total, count=len(results), percent=percent, message=message)


# ---------------------------------------------------------------- notes

@app.post("/api/note/save")
def api_note_save():
    if not STATE["lesson"]:
        return jsonify(ok=False, error="Nothing to save yet. Start a lesson first.")
    with LOCK:
        text = sr.save_note(STATE)
    return jsonify(ok=True, message=text, path=notes_path_text(STATE["doc"]))


def note_files():
    files = []
    if NOTES_DIR.is_dir():
        files += sorted(NOTES_DIR.glob("*.md"))
    if (WORKSPACE / "study_notes.md").is_file():
        files.append(WORKSPACE / "study_notes.md")
    return files


@app.get("/api/notes")
def api_notes():
    return jsonify(ok=True, files=[{"name": f.name, "size": f.stat().st_size,
                                    "modified": datetime.datetime.fromtimestamp(f.stat().st_mtime).strftime("%d %b %Y")}
                                   for f in note_files()], folder=str(NOTES_DIR))


@app.get("/api/notes/<name>")
def api_note_read(name):
    for f in note_files():
        if f.name == name:
            return jsonify(ok=True, name=f.name, text=f.read_text(encoding="utf-8", errors="replace"), path=str(f))
    return jsonify(ok=False, error="That notes file does not exist."), 404


# ---------------------------------------------------------------- your files

@app.get("/api/docs")
def api_docs():
    return jsonify(ok=True, docs=sr.list_documents())


@app.get("/api/doc/outline")
def api_doc_outline():
    name = request.args.get("name", "")
    if name not in sr.list_documents():
        return jsonify(ok=False, error="That file is not loaded."), 404
    return jsonify(ok=True, name=name, outline=sr.doc_outline(name))


@app.post("/api/upload")
def api_upload():
    upload = request.files.get("file")
    if not upload or not upload.filename:
        return jsonify(ok=False, error="Choose a file first.")
    # keep the readable name (spaces are fine), but never let it point outside the uploads folder
    filename = re.sub(r'[\\/:*?"<>|\x00-\x1f]', '_', os.path.basename(upload.filename.replace('\\', '/'))).strip('. ')
    suffix = os.path.splitext(filename)[1].lower()
    if not filename or suffix not in sr.SUPPORTED:
        return jsonify(ok=False, error="I can read .docx, .pdf, .pptx, .txt and .md files.")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    target = UPLOADS / filename
    upload.save(str(target))
    with LOCK:
        name, msgs = step(sr.ingest_docx, str(target))
    if not name:
        return jsonify(ok=False, error=(msgs[-1] if msgs else "I could not read that file."))
    return jsonify(ok=True, name=name, docs=sr.list_documents())


@app.post("/api/doc/delete")
def api_doc_delete():
    name = (request.get_json(force=True).get("name") or "").strip()
    with LOCK:
        store = sr.get_doc_store()
        ids = store.get(where={"doc": name})["ids"]
        if not ids:
            return jsonify(ok=False, error="That file is not loaded.")
        store.delete(ids=ids)
        if STATE["doc"] == name:
            STATE.update(topic="", notes="", docs=[], lesson="", question="", asked=[], key="", doc=None, sec=None)
    return jsonify(ok=True, docs=sr.list_documents())


@app.post("/api/doc/notes")
def api_doc_notes():
    data = request.get_json(force=True)
    name = (data.get("doc") or "").strip()
    picks = [int(s) for s in data.get("secs", [])]
    outline = {o["sec"]: o["title"] for o in sr.doc_outline(name)}
    picks = [s for s in picks if s in outline]
    if not picks:
        return jsonify(ok=False, error="Tick at least one topic first.")
    written = []
    with LOCK:
        for sec in picks:
            docs = sr.fit(sr.doc_chunks(name, sec, 0, 4), 3600)
            if not docs:
                continue
            points, _ = step(sr.RESEARCHER.run, f"Topic: {outline[sec]}\n\nExcerpts:\n{sr.excerpts_text(docs)}")
            if sr.usable(points):
                sr.log_entry({"doc": name}, f"## Notes: {outline[sec]} ({datetime.date.today().isoformat()})\n"
                                            f"{points.strip()}\n\n{sr.sources_line(docs)}")
                written.append(outline[sec])
    return jsonify(ok=True, written=written, path=str(sr.notes_file(name)), file=sr.notes_file(name).name)


# ---------------------------------------------------------------- progress and revision

def progress_items():
    data = sr.load_progress()
    rows = []
    for key, item in data.items():
        weak = sr.accuracy(item) < 0.6 and item["asked"] >= 2
        rows.append({"key": key, "topic": item["topic"], "doc": item.get("doc"), "asked": item["asked"],
                     "percent": round(100 * sr.accuracy(item)), "due": sr.due_text(item), "due_date": item.get("due", ""),
                     "overdue": item.get("due", "") <= datetime.date.today().isoformat(), "weak": weak})
    rows.sort(key=lambda r: (r["due_date"], r["percent"]))
    return rows


@app.get("/api/progress")
def api_progress():
    return jsonify(ok=True, items=progress_items())


@app.post("/api/revise")
def api_revise():
    key = request.get_json(force=True).get("key", "")
    item = sr.load_progress().get(key)
    if not item:
        return jsonify(ok=False, error="I could not find that topic.")
    doc, sec = item.get("doc"), item.get("sec")
    if doc and doc not in sr.list_documents():
        doc, sec = None, None
    with LOCK:
        return jsonify(do_lesson(item["topic"], doc, sec))


# ---------------------------------------------------------------- start

if __name__ == "__main__":
    url = f"http://{HOST}:{PORT}"
    print(f"Study Buddy is running at {url}  (press Ctrl+C to stop)")
    print(f"Model: {sr.CHAT_MODEL}")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=HOST, port=PORT, threaded=True, debug=False)
