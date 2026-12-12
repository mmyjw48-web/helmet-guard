"""Design system for the helmet-detection web app: tokens, CSS, and a small vanilla-JS enhancer.

Everything here is presentation only. Fonts: IBM Plex Sans Arabic (Arabic + Latin in one family).
Icons: Lucide (pinned version). No other front-end libraries.
"""
from __future__ import annotations

import json
from html import escape

import gradio as gr

from i18n import LANGS, t

LUCIDE = "https://cdn.jsdelivr.net/npm/lucide@0.469.0/dist/umd/lucide.min.js"

THEME = gr.themes.Base(
    primary_hue="indigo", secondary_hue="violet", neutral_hue="slate", radius_size="lg",
    font=[gr.themes.GoogleFont("IBM Plex Sans Arabic"), "system-ui", "sans-serif"],
)

CSS = r"""
/* ============ tokens (8px grid) ============ */
:root:root {
  --s1:8px; --s2:16px; --s3:24px; --s4:32px; --s5:48px; --s6:64px; --s7:96px;
  --r-sm:12px; --r-md:16px; --r-lg:24px;
  --ease: cubic-bezier(.22,1,.36,1);
  --accent:#6366f1; --accent-2:#8b5cf6; --accent-soft:rgba(99,102,241,.12);
  --bad:#e5484d; --ok:#30a46c; --idle:#8b95a7;
  --ink:#0b1020; --ink-2:#475069; --ink-3:#7b8499;
  --bg:#f6f7fb; --card:rgba(255,255,255,.78); --card-solid:#fff; --line:rgba(15,23,42,.08);
  --glow: 0 0 0 1px rgba(99,102,241,.25), 0 10px 40px -10px rgba(99,102,241,.45);
  --shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px -8px rgba(15,23,42,.10);
  --shadow-lg: 0 2px 4px rgba(15,23,42,.04), 0 24px 56px -16px rgba(15,23,42,.18);

  --body-background-fill: var(--bg);
  --body-text-color: var(--ink);
  --body-text-color-subdued: var(--ink-3);
  --background-fill-primary: var(--card-solid);
  --background-fill-secondary: color-mix(in srgb, var(--card-solid) 60%, var(--bg));
  --block-background-fill: var(--card);
  --block-border-color: var(--line);
  --border-color-primary: var(--line);
  --block-label-background-fill: transparent;
  --block-label-text-color: var(--ink-2);
  --input-background-fill: var(--card-solid);
  --button-primary-background-fill: linear-gradient(135deg, var(--accent), var(--accent-2));
  --button-primary-background-fill-hover: linear-gradient(135deg, #5b5ef0, #7c4df0);
  --button-primary-text-color: #fff;
  --color-accent: var(--accent);
}
body.dark, :root.dark {
  --ink:#eef0f7; --ink-2:#a7b0c6; --ink-3:#7a849b;
  --bg:#07080f; --card:rgba(22,25,40,.66); --card-solid:#111426; --line:rgba(255,255,255,.08);
  --accent-soft:rgba(129,140,248,.16);
  --glow: 0 0 0 1px rgba(129,140,248,.35), 0 12px 48px -10px rgba(99,102,241,.6);
  --shadow: 0 1px 2px rgba(0,0,0,.4), 0 10px 30px -10px rgba(0,0,0,.6);
  --shadow-lg: 0 2px 4px rgba(0,0,0,.4), 0 30px 70px -20px rgba(0,0,0,.75);
}

/* ============ page ============ */
html {scroll-behavior: smooth;}
body, .gradio-container {font-family: "IBM Plex Sans Arabic", system-ui, sans-serif !important;}
body {
  background:
    radial-gradient(900px 500px at 85% -10%, rgba(99,102,241,.18), transparent 60%),
    radial-gradient(700px 420px at 0% 0%, rgba(139,92,246,.12), transparent 55%), var(--bg) !important;
  background-attachment: fixed !important;
}
body.dark {
  background:
    radial-gradient(900px 520px at 85% -10%, rgba(99,102,241,.28), transparent 60%),
    radial-gradient(700px 420px at 0% 0%, rgba(139,92,246,.18), transparent 55%), var(--bg) !important;
  background-attachment: fixed !important;
}
.gradio-container {
  width: 100% !important; max-width: 1200px !important; margin: 0 auto !important;
  padding: var(--s2) var(--s2) var(--s6) !important; background: transparent !important;
}
.hv button.ghost-btn, .hv button.icon-btn, .hv button.btn.secondary {background: var(--card-solid) !important; color: var(--ink) !important;}
.hv button.fcard {background: var(--card) !important; color: var(--ink) !important;}
.hv button.btn.primary {background: linear-gradient(135deg, var(--accent), var(--accent-2)) !important; color:#fff !important;}
footer.svelte-1rjryqp, .gradio-container > footer, footer {display: none !important;}
.hv {color: var(--ink);}
html.hv-pending .gradio-container {opacity: 0;}
.gradio-container {transition: opacity .35s var(--ease);}
.hv-hidden {display: none !important;}
.hv i[data-lucide], .hv svg.lucide {width: 1.1em; height: 1.1em; stroke-width: 2; flex: none;}

/* ============ motion primitives ============ */
@keyframes rise {from {opacity:0; transform: translateY(18px);} to {opacity:1; transform:none;}}
@keyframes fade {from {opacity:0;} to {opacity:1;}}
@keyframes float {0%,100%{transform:translateY(0);} 50%{transform:translateY(-6px);}}
@keyframes shimmer {0%{background-position:-200% 0;} 100%{background-position:200% 0;}}
@keyframes pop {0%{transform:scale(.96); opacity:0;} 100%{transform:none; opacity:1;}}
@keyframes pulse-ring {0%{box-shadow:0 0 0 0 rgba(99,102,241,.5);} 100%{box-shadow:0 0 0 14px rgba(99,102,241,0);}}
.enter > * {opacity:0; animation: rise .7s var(--ease) forwards; animation-delay: calc(var(--i, 0) * 90ms + 80ms);}
.hv-js .reveal {opacity:0; transform: translateY(24px); transition: opacity .7s var(--ease), transform .7s var(--ease);
         transition-delay: calc(var(--i, 0) * 80ms);}
.hv-js .reveal.in {opacity:1; transform:none;}

/* ============ nav ============ */
.nav {display:flex; align-items:center; justify-content:space-between; gap:var(--s2);
      padding: var(--s1) var(--s2); margin: var(--s1) 0 var(--s3); border-radius: 999px;
      background: var(--card); border: 1px solid var(--line); backdrop-filter: blur(18px) saturate(1.4);
      -webkit-backdrop-filter: blur(18px) saturate(1.4); box-shadow: var(--shadow);
      position: sticky; top: var(--s1); z-index: 50; animation: fade .6s var(--ease) both;}
.brand {display:flex; align-items:center; gap: 12px; font-weight: 700; letter-spacing: -.01em;}
.brand .logo {width: 36px; height: 36px; border-radius: 12px; display:grid; place-items:center; color:#fff;
              background: linear-gradient(135deg, var(--accent), var(--accent-2)); box-shadow: var(--glow);}
.nav-actions {display:flex; align-items:center; gap: var(--s1);}
.icon-btn, .ghost-btn {display:inline-flex; align-items:center; gap:8px; cursor:pointer; border:1px solid var(--line);
      background: var(--card-solid); color: var(--ink); border-radius: 999px; font: inherit; font-weight:600;
      padding: 8px 16px; min-height: 40px; transition: transform .25s var(--ease), box-shadow .25s var(--ease), border-color .25s;}
.icon-btn {width: 40px; padding: 0; justify-content:center;}
.icon-btn:hover, .ghost-btn:hover {transform: translateY(-2px); box-shadow: var(--shadow); border-color: var(--accent);}
.icon-btn:active, .ghost-btn:active {transform: scale(.96);}
.langs {display:inline-flex; gap:2px; padding:3px; border-radius:999px; background: var(--card-solid); border:1px solid var(--line);}
.lang-btn {cursor:pointer; border:0; background:transparent !important; color: var(--ink-2) !important; font: inherit; font-weight:600; font-size:.85rem;
           padding: 6px 12px; border-radius: 999px; min-height: 32px; transition: all .25s var(--ease);}
.lang-btn:hover {color: var(--ink) !important; background: var(--accent-soft) !important;}
.lang-btn[aria-pressed=true] {color:#fff !important; background: linear-gradient(135deg, var(--accent), var(--accent-2)) !important; box-shadow: var(--glow);}
.lang-btn:active {transform: scale(.95);}
.theme-btn .moon {display:none;} body.dark .theme-btn .sun {display:none;} body.dark .theme-btn .moon {display:inline-flex;}

/* ============ hero ============ */
.hero {position:relative; overflow:hidden; border-radius: var(--r-lg); padding: var(--s6) var(--s4) var(--s5);
       background: var(--card); border: 1px solid var(--line); box-shadow: var(--shadow-lg);
       backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);}
.hero::before {content:""; position:absolute; inset:-40% -10% auto auto; width: 520px; height: 520px; border-radius: 50%;
       background: radial-gradient(circle, rgba(99,102,241,.35), transparent 65%); filter: blur(10px);
       animation: float 9s ease-in-out infinite; pointer-events:none;}
.hero::after {content:""; position:absolute; inset:auto auto -45% -8%; width: 420px; height: 420px; border-radius: 50%;
       background: radial-gradient(circle, rgba(139,92,246,.25), transparent 65%); pointer-events:none;}
.hero > * {position: relative; z-index: 1;}
.eyebrow {display:inline-flex; align-items:center; gap:8px; padding: 6px 14px; border-radius: 999px; font-size:.85rem; font-weight:600;
          color: var(--accent); background: var(--accent-soft); border: 1px solid color-mix(in srgb, var(--accent) 30%, transparent);}
.eyebrow .dot {width:8px; height:8px; border-radius:50%; background: var(--ok); animation: pulse-ring 1.8s infinite;}
.hero h1 {font-size: clamp(2.1rem, 5.2vw, 3.75rem); line-height: 1.12; letter-spacing: -.02em; font-weight: 800;
          margin: var(--s2) 0; max-width: 24ch; text-wrap: balance; color: var(--ink);}
.hero h1 .grad, .grad {background: linear-gradient(120deg, var(--accent), var(--accent-2) 55%, #22d3ee); -webkit-background-clip: text;
       background-clip: text; color: transparent !important; -webkit-text-fill-color: transparent;}
.hero p.lead {font-size: clamp(1rem, 1.6vw, 1.2rem); line-height: 1.8; color: var(--ink-2); max-width: 56ch; margin: 0 0 var(--s4);}
.cta {display:flex; flex-wrap:wrap; gap: var(--s2);}
.btn {display:inline-flex; align-items:center; gap:8px; cursor:pointer; border:0; font: inherit; font-weight:700;
      border-radius: 999px; padding: 14px 28px; min-height: 52px; text-decoration:none;
      transition: transform .25s var(--ease), box-shadow .25s var(--ease), filter .25s;}
.btn.primary {color:#fff; background: linear-gradient(135deg, var(--accent), var(--accent-2)); box-shadow: var(--glow);}
.btn.primary:hover {transform: translateY(-3px); filter: brightness(1.08);}
.btn.secondary {color: var(--ink); background: var(--card-solid); border: 1px solid var(--line);}
.btn.secondary:hover {transform: translateY(-3px); box-shadow: var(--shadow); border-color: var(--accent);}
.btn:active {transform: scale(.97);}
.stats {display:grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: var(--s2); margin-top: var(--s5);
        padding-top: var(--s3); border-top: 1px solid var(--line);}
.stat b {display:block; font-size: clamp(1.8rem, 3.4vw, 2.5rem); font-weight: 800; letter-spacing: -.02em; font-variant-numeric: tabular-nums;}
.stat span {color: var(--ink-3); font-size: .9rem;}

/* ============ section headings & feature cards ============ */
.sec-head {margin: var(--s6) 0 var(--s3);}
.sec-head .kicker {color: var(--accent); font-weight: 700; font-size: .9rem; letter-spacing: .02em;}
.sec-head h2 {font-size: clamp(1.6rem, 3.2vw, 2.4rem); line-height:1.2; letter-spacing:-.02em; font-weight: 800; margin: 6px 0 8px;}
.sec-head p {color: var(--ink-2); margin: 0; max-width: 60ch; line-height: 1.8;}
.grid3 {display:grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: var(--s2);}
.fcard {position:relative; text-align:start; cursor:pointer; font: inherit; color: var(--ink); border-radius: var(--r-md);
        padding: var(--s3); border: 1px solid var(--line); background: var(--card); box-shadow: var(--shadow);
        backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
        transition: transform .35s var(--ease), box-shadow .35s var(--ease), border-color .35s;}
.fcard:hover {transform: translateY(-6px); box-shadow: var(--shadow-lg), var(--glow); border-color: color-mix(in srgb, var(--accent) 50%, var(--line));}
.fcard:active {transform: translateY(-2px) scale(.99);}
.fcard .ic {width:48px; height:48px; border-radius: 14px; display:grid; place-items:center; color: var(--accent);
            background: var(--accent-soft); margin-bottom: var(--s2); transition: transform .35s var(--ease);}
.fcard:hover .ic {transform: scale(1.1) rotate(-4deg);}
.fcard h3 {margin: 0 0 6px; font-size: 1.15rem; font-weight: 700;}
.fcard p {margin: 0; color: var(--ink-2); line-height: 1.7; font-size: .95rem;}
.fcard .go {display:inline-flex; align-items:center; gap:6px; margin-top: var(--s2); color: var(--accent); font-weight:700; font-size:.9rem;}
.steps {counter-reset: s; display:grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: var(--s2);}
.step {padding: var(--s3); border-radius: var(--r-md); background: var(--card); border: 1px solid var(--line); box-shadow: var(--shadow);}
.step::before {counter-increment: s; content: counter(s); display:grid; place-items:center; width:36px; height:36px; border-radius:50%;
               font-weight:800; color:#fff; background: linear-gradient(135deg, var(--accent), var(--accent-2)); margin-bottom: var(--s2);}
.step h3 {margin:0 0 6px; font-size:1.05rem;} .step p {margin:0; color: var(--ink-2); line-height:1.7; font-size:.95rem;}

/* ============ workspace (gradio components) ============ */
#workspace {scroll-margin-top: 88px;}
.ws-card {border-radius: var(--r-lg) !important; border: 1px solid var(--line) !important; background: var(--card) !important;
          box-shadow: var(--shadow-lg) !important; backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); padding: var(--s2) !important;}
.gradio-container .block, .gradio-container .form {border-radius: var(--r-md) !important; border-color: var(--line) !important;}
.gradio-container .block {transition: border-color .25s var(--ease), box-shadow .25s var(--ease);}
.gradio-container .block:hover {border-color: color-mix(in srgb, var(--accent) 35%, var(--line)) !important;}
.gradio-container input, .gradio-container textarea, .gradio-container select {border-radius: var(--r-sm) !important;
  transition: box-shadow .25s var(--ease), border-color .25s var(--ease);}
.gradio-container input:focus, .gradio-container textarea:focus, .gradio-container select:focus {
  border-color: var(--accent) !important; box-shadow: 0 0 0 4px var(--accent-soft) !important; outline: none;}
:focus-visible {outline: 2px solid var(--accent); outline-offset: 3px; border-radius: 8px;}
.gradio-container button.primary {min-height: 52px; font-size: 1.05rem !important; font-weight: 700 !important; border: 0 !important;
  border-radius: 999px !important; background: linear-gradient(135deg, var(--accent), var(--accent-2)) !important; box-shadow: var(--glow);
  transition: transform .25s var(--ease), filter .25s, box-shadow .25s var(--ease);}
.gradio-container button.primary:hover {transform: translateY(-2px); filter: brightness(1.08);}
.gradio-container button.primary:active {transform: scale(.97);}
.gradio-container button.secondary, .gradio-container button.stop {border-radius: 999px !important;}
/* tabs = segmented control */
.gradio-container .tab-wrapper, .gradio-container .tab-container {border: 0 !important;}
.gradio-container .tab-container {display:inline-flex !important; gap: 4px; padding: 4px; border-radius: 999px; background: var(--card);
  border: 1px solid var(--line) !important; box-shadow: var(--shadow); margin-bottom: var(--s2);}
.gradio-container .tab-container::after {display:none !important;}
.gradio-container button[role=tab] {display:inline-flex; align-items:center; gap:8px; border-radius: 999px !important; border: 0 !important;
  padding: 10px 22px !important; font-weight: 600; color: var(--ink-2); background: transparent; transition: all .3s var(--ease);}
.gradio-container button[role=tab]:hover {color: var(--ink); background: var(--accent-soft);}
.gradio-container button[role=tab][aria-selected=true] {color:#fff !important; background: linear-gradient(135deg, var(--accent), var(--accent-2)) !important;
  box-shadow: var(--glow);}
.gradio-container button[role=tab] svg {width: 18px; height: 18px;}
.gradio-container .tabitem {animation: rise .5s var(--ease) both; border: 0 !important; background: transparent !important; padding: var(--s1) 0 0 !important;}
/* upload zone */
.gradio-container .upload-container, .gradio-container [data-testid=image] .image-container {border-radius: var(--r-md);}
.gradio-container .block:has(.upload-container) {border: 2px dashed color-mix(in srgb, var(--accent) 40%, var(--line)) !important; background: var(--accent-soft) !important;}
.gradio-container .progress-bar, .gradio-container .progress-level-inner {background: linear-gradient(90deg, var(--accent), var(--accent-2)) !important;}

/* ============ result card & skeleton ============ */
.vcard {position:relative; border-radius: var(--r-md); padding: var(--s3);
        border: 1px solid var(--line); background: var(--card-solid); box-shadow: var(--shadow); overflow:hidden;
        animation: pop .55s var(--ease) both;}
.vcard::before {content:""; position:absolute; inset: 0 0 auto 0; height: 4px; background: var(--idle);}
.vcard.bad::before {background: linear-gradient(90deg, var(--bad), #ff8a8e);}
.vcard.ok::before {background: linear-gradient(90deg, var(--ok), #6ee7b7);}
.vcard .head {display:flex; align-items:center; gap: 12px; margin-bottom: var(--s2);}
.vcard .badge {width: 44px; height: 44px; border-radius: 14px; display:grid; place-items:center; flex:none;
               color: var(--idle); background: color-mix(in srgb, var(--idle) 15%, transparent);}
.vcard.bad .badge {color: var(--bad); background: color-mix(in srgb, var(--bad) 14%, transparent);}
.vcard.ok .badge {color: var(--ok); background: color-mix(in srgb, var(--ok) 14%, transparent);}
.vcard .badge svg {width: 24px; height: 24px;}
.vcard .title {font-size: 1.25rem; font-weight: 800; letter-spacing: -.01em; margin: 0; color: var(--ink);}
.vcard .sub {margin: 2px 0 0; color: var(--ink-3); font-size: .9rem;}
.metrics {display:grid; grid-template-columns: repeat(auto-fit, minmax(112px, 1fr)); gap: var(--s1);}
.metric {padding: 12px 14px; border-radius: var(--r-sm); background: var(--accent-soft); text-align: start;
         transition: transform .3s var(--ease);}
.metric:hover {transform: translateY(-3px);}
.metric b, .stat b {direction: ltr; unicode-bidi: isolate;}
html[dir=rtl] .metric b, html[dir=rtl] .stat b {text-align: right;}
html[dir=ltr] .metric b, html[dir=ltr] .stat b {text-align: left;}
html[dir=ltr] .fcard .go svg {transform: scaleX(-1);}
.metric b {display:block; font-size: 1.6rem; font-weight: 800; line-height: 1.2; font-variant-numeric: tabular-nums;}
.metric span {color: var(--ink-3); font-size: .8rem;}
.vcard.bad .metric:first-child b {color: var(--bad);} .vcard.ok .metric:first-child b {color: var(--ok);}
.sk {border-radius: 10px; background: linear-gradient(90deg, var(--line) 25%, color-mix(in srgb, var(--accent) 14%, var(--line)) 50%, var(--line) 75%);
     background-size: 200% 100%; animation: shimmer 1.4s linear infinite;}
.sk-row {display:flex; gap:12px; align-items:center; margin-bottom: var(--s2);}
.sk-badge {width:44px; height:44px; border-radius:14px;} .sk-title {height: 22px; flex:1; max-width: 240px;}
.sk-metric {height: 68px; border-radius: var(--r-sm);}
.sk-img {height: 280px; border-radius: var(--r-md);}

/* ============ before / after slider ============ */
.ba {position:relative; direction:ltr; overflow:hidden; border-radius: var(--r-md); border: 1px solid var(--line); background:#000;
     user-select:none; --pos: 50%; box-shadow: var(--shadow);}
.ba img {display:block; width:100%; height:auto; pointer-events:none;}
.ba .top {position:absolute; inset:0; clip-path: inset(0 0 0 var(--pos));}
.ba .line {position:absolute; top:0; bottom:0; left: var(--pos); width:2px; background:#fff; transform: translateX(-1px); box-shadow: 0 0 12px rgba(0,0,0,.5);}
.ba .knob {position:absolute; top:50%; left:50%; width:44px; height:44px; border-radius:50%; transform: translate(-50%,-50%);
           display:grid; place-items:center; color: var(--accent); background:#fff; box-shadow: var(--shadow-lg); transition: transform .25s var(--ease);}
.ba:hover .knob {transform: translate(-50%,-50%) scale(1.1);}
.ba .tag {position:absolute; top:12px; padding: 4px 12px; border-radius:999px; font-size:.78rem; font-weight:700; color:#fff;
          background: rgba(0,0,0,.55); backdrop-filter: blur(6px);} .ba .tag.a {left:12px;} .ba .tag.b {right:12px;}
.ba input[type=range] {position:absolute; inset:0; width:100%; height:100%; margin:0; opacity:0; cursor: ew-resize;}
.ba:focus-within {outline: 2px solid var(--accent); outline-offset: 3px;}
.empty-note {padding: var(--s4); text-align:center; color: var(--ink-3); border: 1px dashed var(--line); border-radius: var(--r-md);}

.tip {display:flex; gap:12px; align-items:flex-start; padding: var(--s2); border-radius: var(--r-md); margin-bottom: var(--s2);
      background: var(--accent-soft); border: 1px solid color-mix(in srgb, var(--accent) 22%, transparent); color: var(--ink-2); line-height: 1.7;}
.tip svg {color: var(--accent); margin-top: 3px;}
.cam-tip {flex-wrap: wrap; align-items: center;} .cam-tip .btn {padding: 10px 22px; min-height: 44px; flex: none;}
.cam-tip .btn svg {color: #fff; margin: 0;}
.foot {margin-top: var(--s6); padding-top: var(--s3); border-top: 1px solid var(--line); display:flex; flex-wrap:wrap; gap: var(--s2);
       justify-content: space-between; color: var(--ink-3); font-size: .88rem;}

/* ============ responsive ============ */
@media (max-width: 720px) {
  .hero {padding: var(--s4) var(--s2) var(--s3);} .nav .brand span.t {font-size:.95rem;}
  .gradio-container {padding: var(--s1) var(--s1) var(--s5) !important;}
  .gradio-container .tab-container {display:flex !important; width:100%; overflow-x:auto;}
  .gradio-container button[role=tab] {padding: 10px 14px !important; flex: 1; justify-content:center;}
  .btn {width:100%; justify-content:center;} .sec-head {margin-top: var(--s5);}
  .nav {border-radius: var(--r-md); flex-wrap: wrap;} .nav-actions {flex-wrap: wrap; gap: 6px;} .ghost-btn span {display:none;} .ghost-btn {padding: 8px 12px;}
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {animation-duration: .001ms !important; animation-iteration-count: 1 !important; transition-duration: .001ms !important; scroll-behavior:auto !important;}
  .reveal, .hv-js .reveal, .enter > * {opacity:1 !important; transform:none !important;}
}
"""

JS = r"""
(function () {
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var TAB_ICONS = ['image', 'film', 'camera', 'cctv'];            // by tab position: independent of the UI language
  var LANG_DIR = {en: 'ltr', ar: 'rtl', id: 'ltr'};
  var de = document.documentElement;

  function detectLang() {
    var s = null; try { s = localStorage.getItem('hv-lang'); } catch (e) {}
    if (s && LANG_DIR[s]) return s;
    var nav = navigator.languages || [navigator.language || 'en'];
    for (var i = 0; i < nav.length; i++) { var c = String(nav[i]).slice(0, 2).toLowerCase(); if (LANG_DIR[c]) return c; }
    return 'en';
  }
  function setLang(l, persist) {
    de.lang = l; de.dir = LANG_DIR[l];
    if (persist) { try { localStorage.setItem('hv-lang', l); } catch (e) {} }
    if (window.HV_TITLES && window.HV_TITLES[l]) document.title = window.HV_TITLES[l];
  }
  window.hvLang = function () { var l = detectLang(); setLang(l, false); return l; };   // called by the page on load
  window.hvReady = function () { de.classList.remove('hv-pending'); if (window.HV_TITLES) document.title = window.HV_TITLES[detectLang()] || document.title; };
  setLang(detectLang(), false);                    // direction + language are correct before the app paints
  de.classList.add('hv-pending'); setTimeout(window.hvReady, 3000);   // failsafe: never leave the page hidden

  function applyTheme(t) {
    document.body.classList.toggle('dark', t === 'dark');
    document.documentElement.classList.toggle('dark', t === 'dark');
    try { localStorage.setItem('hv-theme', t); } catch (e) {}
  }
  function initTheme() {
    var t = null; try { t = localStorage.getItem('hv-theme'); } catch (e) {}
    if (!t) t = window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    applyTheme(t);
  }

  function gotoTab(idx) {
    var tabs = document.querySelectorAll('button[role=tab]');
    if (tabs[idx]) tabs[idx].click();
    var ws = document.getElementById('workspace');
    if (ws) ws.scrollIntoView({behavior: reduce ? 'auto' : 'smooth', block: 'start'});
  }

  document.addEventListener('click', function (e) {
    var el = e.target.closest('[data-action]');
    if (!el) return;
    var a = el.getAttribute('data-action');
    if (a === 'theme') applyTheme(document.body.classList.contains('dark') ? 'light' : 'dark');
    else if (a === 'tab') gotoTab(parseInt(el.getAttribute('data-tab'), 10));
    else if (a === 'lang') { setLang(el.getAttribute('data-lang'), true); var ab = document.getElementById('hv-apply'); if (ab) ab.click(); }
    else if (a === 'open-cam') {
      var box = document.getElementById('hv-cam');  // the camera-only photo box
      var cams = box ? [].slice.call(box.querySelectorAll('button'))
        .filter(function (b) { return b.offsetParent !== null && b.textContent.trim(); }) : [];  // "access webcam"
      if (cams[0]) cams[0].click();
      if (box) box.scrollIntoView({behavior: reduce ? 'auto' : 'smooth', block: 'center'});
    }
    else if (a === 'scroll') { var t = document.querySelector(el.getAttribute('data-target')); if (t) t.scrollIntoView({behavior: reduce ? 'auto' : 'smooth'}); }
  });
  document.addEventListener('input', function (e) {
    if (e.target.classList && e.target.classList.contains('ba-range'))
      e.target.closest('.ba').style.setProperty('--pos', e.target.value + '%');
  });

  var io = 'IntersectionObserver' in window ? new IntersectionObserver(function (entries) {
    entries.forEach(function (en) {
      if (!en.isIntersecting) return;
      var el = en.target; io.unobserve(el);
      if (el.classList.contains('reveal')) el.classList.add('in');
      if (el.hasAttribute('data-count')) count(el);
    });
  }, {threshold: 0.15}) : null;

  function count(el) {
    var to = parseFloat(el.getAttribute('data-count')), suf = el.getAttribute('data-suffix') || '';
    if (reduce || isNaN(to)) { el.textContent = (isNaN(to) ? '' : to) + suf; return; }
    var t0 = performance.now(), dur = 900, dec = (String(to).split('.')[1] || '').length;
    (function step(t) {
      var p = Math.min(1, (t - t0) / dur), v = to * (1 - Math.pow(1 - p, 3));
      el.textContent = v.toFixed(dec) + suf;
      if (p < 1) requestAnimationFrame(step);
    })(t0);
  }

  document.documentElement.classList.add('hv-js');
  var queued = false;
  function enhance() {
    queued = false;
    document.querySelectorAll('button[role=tab]').forEach(function (b, i) {   // re-add if a label update wiped the icon
      if (TAB_ICONS[i] && !b.querySelector('svg.lucide, i[data-lucide]'))
        b.insertAdjacentHTML('afterbegin', '<i data-lucide="' + TAB_ICONS[i] + '"></i>');
    });
    document.querySelectorAll('.reveal:not([data-o]), [data-count]:not([data-o])').forEach(function (el) {
      el.setAttribute('data-o', '1');
      if (io) io.observe(el); else { el.classList.add('in'); count(el); }
    });
    // only turn *new* <i data-lucide> placeholders into SVG (re-running on finished SVGs caused an endless loop)
    var up = window.HV_UP && window.HV_UP[de.lang];
    if (up) document.querySelectorAll('span.or').forEach(function (orEl) {
      var wrap = orEl.parentElement; if (!wrap) return;
      var nodes = [].filter.call(wrap.childNodes, function (n) { return n.nodeType === 3 && n.textContent.trim(); });
      if (orEl.textContent !== up.or) orEl.textContent = up.or;
      if (nodes[0] && nodes[0].textContent.trim() !== up.drop) nodes[0].textContent = up.drop;
      if (nodes[1] && nodes[1].textContent.trim() !== up.click) nodes[1].textContent = up.click;
      var btn = wrap.closest('button'); if (btn && btn.getAttribute('aria-label') !== up.aria) btn.setAttribute('aria-label', up.aria);
    });
    if (window.lucide && document.querySelector('i[data-lucide]')) window.lucide.createIcons();
  }
  function schedule() { if (!queued) { queued = true; requestAnimationFrame(enhance); } }

  window.__hvIcons = function () { schedule(); };
  function boot() {
    initTheme();
    new MutationObserver(schedule).observe(document.body, {childList: true, subtree: true});
    schedule();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
  window.addEventListener('load', function () { setTimeout(function () { initTheme(); schedule(); }, 400); });
})();
"""

_TITLES = json.dumps({c: t(c, "page.title") for c in LANGS}, ensure_ascii=False)
_UPLOAD = json.dumps({c: {"drop": t(c, "up.video.drop"), "or": t(c, "up.or"), "click": t(c, "up.click"), "aria": t(c, "up.video.aria")}
                      for c in LANGS}, ensure_ascii=False)

HEAD = f"""
<meta name="color-scheme" content="light dark">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap" rel="stylesheet">
<style id="hv-css">{CSS}</style>
<script>window.HV_TITLES = {_TITLES}; window.HV_UP = {_UPLOAD};</script>
<script>{JS}</script>
<script defer src="{LUCIDE}" onload="window.__hvIcons && window.__hvIcons()"></script>
"""




# ----------------------------------------------------------------- html builders (all text comes from locales/*.json)
def icon(name: str, cls: str = "") -> str:
    return f'<i data-lucide="{name}" class="{cls}"></i>'


def _e(s) -> str:
    return escape(str(s))


def metric(label, value, suffix=""):
    if isinstance(value, (int, float)):
        b = f'<b data-count="{value}" data-suffix="{_e(suffix)}">{value}{_e(suffix)}</b>'
    else:
        b = f"<b>{_e(value)}{_e(suffix)}</b>"
    return f'<div class="metric">{b}<span>{_e(label)}</span></div>'


def card(kind, title, sub, metrics):
    ic = {"bad": "triangle-alert", "ok": "circle-check", "none": "scan-line"}[kind]
    body = "".join(metric(*m) if len(m) > 2 else metric(m[0], m[1]) for m in metrics)
    return (f'<div class="vcard {kind}" role="status" aria-live="polite"><div class="head">'
            f'<div class="badge">{icon(ic)}</div><div><h3 class="title">{_e(title)}</h3>'
            f'<p class="sub">{_e(sub)}</p></div></div><div class="metrics">{body}</div></div>')


def empty_card(lang) -> str:
    return card("none", t(lang, "res.wait.title"), t(lang, "res.wait.sub"), [])


def camera_wait_card(lang) -> str:
    """The camera tab's idle card: it must not ask for an upload."""
    return card("none", t(lang, "res.wait.title"), t(lang, "cam.wait"), [])


def counter_card(lang, helmet: int | None = 0, no_helmet: int | None = 0) -> str:
    """Running totals of counted riders. None shows a dash (tracking is off, so riders cannot be counted)."""
    off = helmet is None
    values = (("cnt.helmet", helmet, "var(--ok)"), ("cnt.no_helmet", no_helmet, "var(--bad)"),
              ("cnt.total", None if off else helmet + no_helmet, "var(--ink)"))  # total = all riders counted
    body = "".join(f'<div class="metric"><b style="color:{color};font-size:2rem">{"—" if off else int(v)}</b>'
                   f'<span>{_e(t(lang, key))}</span></div>' for key, v, color in values)
    return (f'<div class="vcard" role="status"><div class="head"><div class="badge">{icon("scan-line")}</div>'
            f'<div><h3 class="title">{_e(t(lang, "cnt.title"))}</h3>'
            f'<p class="sub">{_e(t(lang, "cnt.off" if off else "cnt.note"))}</p></div></div>'
            f'<div class="metrics">{body}</div></div>')


SKELETON = ('<div class="vcard" aria-busy="true"><div class="sk-row"><div class="sk sk-badge"></div>'
            '<div class="sk sk-title"></div></div><div class="metrics"><div class="sk sk-metric"></div>'
            '<div class="sk sk-metric"></div><div class="sk sk-metric"></div></div></div>')


def compare_html(before_b64: str, after_b64: str, lang) -> str:
    return (f'<div class="ba"><img src="data:image/jpeg;base64,{before_b64}" alt="{_e(t(lang, "cmp.before"))}">'
            f'<div class="top"><img src="data:image/jpeg;base64,{after_b64}" alt="{_e(t(lang, "cmp.after"))}"></div>'
            f'<div class="line"><span class="knob">{icon("chevrons-left-right")}</span></div>'
            f'<span class="tag a">{_e(t(lang, "cmp.before"))}</span><span class="tag b">{_e(t(lang, "cmp.after"))}</span>'
            f'<input class="ba-range" type="range" min="0" max="100" value="50" aria-label="{_e(t(lang, "cmp.aria"))}"></div>')


def empty_compare(lang) -> str:
    return f'<div class="empty-note">{icon("columns-2")}<p>{_e(t(lang, "cmp.empty"))}</p></div>'


def _hl(text: str) -> str:
    """Escape, then turn [[word]] into the gradient-highlighted word."""
    return _e(text).replace("[[", '<span class="grad">').replace("]]", "</span>")


def lang_switch(lang) -> str:
    btns = "".join(
        f'<button class="lang-btn" data-action="lang" data-lang="{c}" lang="{c}" aria-pressed="{str(c == lang).lower()}">{_e(m["name"])}</button>'
        for c, m in LANGS.items())
    return f'<div class="langs" role="group" aria-label="{_e(t(lang, "nav.lang"))}">{btns}</div>'


def _card(idx: int, key: str, ic: str, lang) -> str:
    return (f'<button class="fcard reveal" style="--i:{idx}" data-action="tab" data-tab="{idx}"><div class="ic">{icon(ic)}</div>'
            f'<h3>{_e(t(lang, f"card.{key}.title"))}</h3><p>{_e(t(lang, f"card.{key}.desc"))}</p>'
            f'<span class="go">{_e(t(lang, "common.start"))}{icon("arrow-left")}</span></button>')


def _last_stat(lang, server: bool) -> str:
    if server:
        return f'<div class="stat"><b data-count="3">3</b><span>{_e(t(lang, "stat.languages"))}</span></div>'
    return f'<div class="stat"><b data-count="100" data-suffix="%">100%</b><span>{_e(t(lang, "stat.local"))}</span></div>'


def hero_html(model_name: str, n_classes: int, lang, server: bool = False, max_res: int = 1280) -> str:
    cards = "".join(_card(i, k, ic, lang) for i, (k, ic) in enumerate(
        [("image", "image"), ("video", "film"), ("camera", "camera"), ("cctv", "cctv")]))
    return f"""
<div class="hv">
  <nav class="nav" aria-label="{_e(t(lang, "nav.lang"))}">
    <div class="brand"><span class="logo">{icon("hard-hat")}</span><span class="t">Helmet Guard</span></div>
    <div class="nav-actions">
      <button class="ghost-btn" data-action="scroll" data-target="#how">{icon("circle-help")}<span>{_e(t(lang, "nav.how"))}</span></button>
      {lang_switch(lang)}
      <button class="icon-btn theme-btn" data-action="theme" aria-label="{_e(t(lang, "nav.theme"))}">
        <span class="sun">{icon("sun")}</span><span class="moon">{icon("moon")}</span></button>
    </div>
  </nav>
  <section class="hero enter" aria-labelledby="h1">
    <div style="--i:0"><span class="eyebrow"><span class="dot"></span>{_e(model_name)} · YOLOv8</span></div>
    <h1 id="h1" style="--i:1">{_hl(t(lang, "hero.title"))}</h1>
    <p class="lead" style="--i:2">{_e(t(lang, "hero.lead"))}</p>
    <div class="cta" style="--i:3">
      <button class="btn primary" data-action="tab" data-tab="0">{icon("scan-line")}<span>{_e(t(lang, "hero.cta_start"))}</span></button>
      <button class="btn secondary" data-action="scroll" data-target="#how">{icon("layers")}<span>{_e(t(lang, "hero.cta_how"))}</span></button>
    </div>
    <div class="stats" style="--i:4">
      <div class="stat"><b data-count="{n_classes}">{n_classes}</b><span>{_e(t(lang, "stat.classes"))}</span></div>
      <div class="stat"><b data-count="4">4</b><span>{_e(t(lang, "stat.modes"))}</span></div>
      <div class="stat"><b data-count="{max_res}" data-suffix="px">{max_res}px</b><span>{_e(t(lang, "stat.res"))}</span></div>
      {_last_stat(lang, server)}
    </div>
  </section>

  <div class="sec-head reveal in"><div class="kicker">{_e(t(lang, "modes.kicker"))}</div><h2>{_e(t(lang, "modes.title"))}</h2>
    <p>{_e(t(lang, "modes.desc"))}</p></div>
  <div class="grid3">{cards}</div>

  <div class="sec-head reveal in" id="workspace"><div class="kicker">{_e(t(lang, "ws.kicker"))}</div><h2>{_e(t(lang, "ws.title"))}</h2></div>
</div>"""


def how_html(lang, limits=None) -> str:
    online = ""
    if limits:
        video, live, upload = limits
        online = f'<div class="tip">{icon("info")}<div>{_e(t(lang, "foot.online", video=video, live=live, upload=upload))}</div></div>'
    steps = "".join(
        f'<div class="step reveal" style="--i:{i}"><h3>{_e(t(lang, f"how.s{i + 1}.title"))}</h3><p>{_e(t(lang, f"how.s{i + 1}.desc"))}</p></div>'
        for i in range(3))
    return f"""
<div class="hv">
  <div class="sec-head reveal" id="how"><div class="kicker">{_e(t(lang, "how.kicker"))}</div><h2>{_e(t(lang, "how.title"))}</h2>
    <p>{_e(t(lang, "how.desc"))}</p></div>
  <div class="steps">{steps}</div>
  {online}
  <div class="foot reveal"><span>{_e(t(lang, "foot.1"))}</span><span>{_e(t(lang, "foot.2"))}</span></div>
  <div class="foot reveal"><span>{_e(t(lang, "foot.credit"))} <a href="https://universe.roboflow.com/helmet-and-number-plate-detection-project/helmet-and-number-plate-detection-for-motorbike-safety-iityz" target="_blank" rel="noopener">Helmet and Number Plate Detection Project</a>
</div>"""


def _tip(ic: str, title: str, body: str, extra: str = "", cls: str = "") -> str:
    return (f'<div class="hv tip {cls}">{icon(ic)}<div style="flex:1"><b>{_e(title)}</b> {_e(body)}</div>{extra}</div>')


def tip_camera(lang) -> str:
    btn = f'<button class="btn primary" data-action="open-cam">{icon("video")}<span>{_e(t(lang, "tip.camera.btn"))}</span></button>'
    return _tip("camera", t(lang, "tip.camera.title"), t(lang, "tip.camera.body"), btn, "cam-tip")


def tip_live(lang, seconds: int) -> str:
    return _tip("video", t(lang, "tip.live.title"), t(lang, "tip.live.body", min=seconds // 60))


def tip_cctv(lang) -> str:
    return _tip("info", t(lang, "tip.cctv.title"), t(lang, "tip.cctv.body"))


def tip_cctv_public(lang, seconds: int) -> str:
    return _tip("shield-check", t(lang, "tip.cctv_public.title"), t(lang, "tip.cctv_public.body", sec=seconds))
