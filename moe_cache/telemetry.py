"""Non-blocking step telemetry and a self-contained 2D cache atlas report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

_TIER_TO_INT = {"L1": 1, "L2": 2, "L3": 3, 1: 1, 2: 2, 3: 3}


class TelemetryRecorder:
    """O(1) in-memory aggregation; no disk or JSON work on the hot path."""

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        enabled: bool = True,
        keep_events: bool = False,
        max_events: int = 200_000,
        metadata: Optional[dict] = None,
    ) -> None:
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.enabled = bool(enabled)
        self.keep_events = bool(keep_events)
        self.max_events = int(max_events)
        self.metadata = dict(metadata or {})
        self.events: List[tuple] = []

        n = self.num_layers * self.num_experts
        self._act = [0] * n
        self._tier = [[0, 0, 0] for _ in range(n)]
        self._layer_access = [0] * self.num_layers
        self._layer_hits = [0] * self.num_layers
        self._total_events = 0
        self._l1_hits = 0
        self._tier_loads = {"L2": 0, "L3": 0}
        self._k_sum = 0
        self._k_n = 0
        self._steps: Dict[int, dict] = {}
        self._current_step: Optional[int] = None
        self._cur = {
            "accesses": 0,
            "hits": 0,
            "k_sum": 0,
            "events": 0,
            "transfer_ms": 0.0,
        }
        self._raw_step_start = 0

    def reset(self) -> None:
        """Clear aggregates without touching the hot-path data structures."""
        n = self.num_layers * self.num_experts
        self.events.clear()
        self._act = [0] * n
        self._tier = [[0, 0, 0] for _ in range(n)]
        self._layer_access = [0] * self.num_layers
        self._layer_hits = [0] * self.num_layers
        self._total_events = 0
        self._l1_hits = 0
        self._tier_loads = {"L2": 0, "L3": 0}
        self._k_sum = 0
        self._k_n = 0
        self._steps.clear()
        self._current_step = None
        self._cur = {
            "accesses": 0,
            "hits": 0,
            "k_sum": 0,
            "events": 0,
            "transfer_ms": 0.0,
        }
        self._raw_step_start = 0

    # ---------------------------------------------------------------- records
    def start_step(self, step: int) -> None:
        if not self.enabled:
            return
        if self._current_step == step:
            return
        if self._current_step is not None and self._cur["events"] > 0:
            # Previous step was never explicitly ended: record it with 0 ms.
            self.end_step(self._current_step, 0.0)
        self._current_step = int(step)
        self._cur = {
            "accesses": 0,
            "hits": 0,
            "k_sum": 0,
            "events": 0,
            "transfer_ms": 0.0,
        }
        self._raw_step_start = len(self.events)

    def record(
        self,
        step: int,
        layer: int,
        expert_id: int,
        tier_hit: str | int,
        router_prob: float,
        active_k: int,
        transfer_ms: float = 0.0,
        step_ms: float = 0.0,
    ) -> None:
        """Hot path: a handful of integer/float updates, never blocks."""
        if not self.enabled:
            return
        if self._current_step != step:
            self.start_step(step)
        if not (0 <= layer < self.num_layers):
            raise IndexError(f"layer {layer} out of range")
        if not (0 <= expert_id < self.num_experts):
            raise IndexError(f"expert {expert_id} out of range")
        tier = _TIER_TO_INT.get(tier_hit)
        if tier is None:
            raise ValueError(f"tier_hit must be L1/L2/L3, got {tier_hit!r}")
        idx = layer * self.num_experts + expert_id
        self._act[idx] += 1
        self._tier[idx][tier - 1] += 1
        self._total_events += 1
        self._layer_access[layer] += 1
        self._cur["accesses"] += 1
        self._cur["events"] += 1
        self._cur["k_sum"] += int(active_k)
        self._cur["transfer_ms"] += float(transfer_ms)
        self._k_sum += int(active_k)
        self._k_n += 1
        if tier == 1:
            self._l1_hits += 1
            self._cur["hits"] += 1
            self._layer_hits[layer] += 1
        else:
            self._tier_loads["L2" if tier == 2 else "L3"] += 1
        if self.keep_events and len(self.events) < self.max_events:
            self.events.append(
                (
                    int(step),
                    int(layer),
                    int(expert_id),
                    tier,
                    float(router_prob),
                    int(active_k),
                    float(transfer_ms),
                    float(step_ms),
                )
            )

    def end_step(
        self,
        step: int,
        step_ms: float,
        active_k: Optional[float] = None,
        extra: Optional[dict] = None,
    ) -> None:
        if not self.enabled:
            return
        if self._current_step != step:
            self.start_step(step)
        accesses = max(1, self._cur["accesses"])
        avg_k = (
            float(active_k)
            if active_k is not None
            else (self._cur["k_sum"] / accesses if self._cur["accesses"] else 0.0)
        )
        entry = {
            "step": int(step),
            "step_ms": float(step_ms),
            "hit_rate": 100.0 * self._cur["hits"] / accesses,
            "avg_active_k": avg_k,
            "accesses": int(self._cur["accesses"]),
            "hits": int(self._cur["hits"]),
            "transfer_ms": float(self._cur["transfer_ms"]),
        }
        if extra:
            entry.update(extra)
        self._steps[int(step)] = entry
        if self.keep_events and self.events:
            # Backfill the final step latency into raw events.
            for i in range(self._raw_step_start, len(self.events)):
                e = list(self.events[i])
                if e[7] == 0.0:
                    e[7] = float(step_ms)
                    self.events[i] = tuple(e)
        self._cur = {
            "accesses": 0,
            "hits": 0,
            "k_sum": 0,
            "events": 0,
            "transfer_ms": 0.0,
        }

    # --------------------------------------------------------------- summaries
    def summary(self, metadata: Optional[dict] = None) -> dict:
        activation = [
            self._act[l * self.num_experts : (l + 1) * self.num_experts]
            for l in range(self.num_layers)
        ]
        tier_l1 = [
            [self._tier[l * self.num_experts + e][0] for e in range(self.num_experts)]
            for l in range(self.num_layers)
        ]
        tier_l2 = [
            [self._tier[l * self.num_experts + e][1] for e in range(self.num_experts)]
            for l in range(self.num_layers)
        ]
        tier_l3 = [
            [self._tier[l * self.num_experts + e][2] for e in range(self.num_experts)]
            for l in range(self.num_layers)
        ]
        total = self._total_events
        timeline = [self._steps[k] for k in sorted(self._steps)]
        meta = dict(self.metadata)
        if metadata:
            meta.update(metadata)
        return {
            "meta": meta,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "total_events": total,
            "total_steps": len(self._steps),
            "l1_hits": self._l1_hits,
            "tier_loads": dict(self._tier_loads),
            "hit_rate": (100.0 * self._l1_hits / total) if total else 0.0,
            "avg_active_k": (self._k_sum / self._k_n) if self._k_n else 0.0,
            "activation": activation,
            "tier_hits": {"L1": tier_l1, "L2": tier_l2, "L3": tier_l3},
            "layer_totals": list(self._layer_access),
            "layer_hit_rate": [
                (100.0 * self._layer_hits[l] / self._layer_access[l])
                if self._layer_access[l]
                else 0.0
                for l in range(self.num_layers)
            ],
            "timeline": timeline,
            "events": self.events if self.keep_events else [],
            "event_fields": [
                "step",
                "layer",
                "expert_id",
                "tier",
                "router_prob",
                "active_k",
                "transfer_ms",
                "step_ms",
            ],
        }

    def export_json(self, path: str | Path, metadata: Optional[dict] = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.summary(metadata), indent=2, allow_nan=False),
            encoding="utf-8",
        )
        return path


def export_atlas_html(
    recorder: TelemetryRecorder,
    path: str | Path,
    title: str = "MoE Tiered Cache — Brain Atlas",
    metadata: Optional[dict] = None,
) -> Path:
    """Write a dependency-free interactive activation/cache heatmap."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = recorder.summary(metadata)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    payload = payload.replace("</", "<\\/")
    html = _HTML_TEMPLATE.replace("__TITLE__", _escape(title)).replace(
        "__DATA__", payload
    )
    path.write_text(html, encoding="utf-8")
    return path


def _escape(s: str) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{
  --bg:#080b12; --panel:#0f1420; --panel2:#141b2b; --line:#243049;
  --text:#dbe6ff; --muted:#8494b5; --accent:#5eead4; --hot:#fb7185;
  --l1:#5eead4; --l2:#60a5fa; --l3:#a78bfa; --warn:#fbbf24;
}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--text);
  font-family:"Segoe UI",Inter,system-ui,-apple-system,sans-serif}
body{padding:22px 26px 48px;max-width:1500px;margin:0 auto}
header{display:flex;justify-content:space-between;align-items:flex-end;gap:20px;
  border-bottom:1px solid var(--line);padding-bottom:16px;margin-bottom:18px;flex-wrap:wrap}
h1{font-size:23px;margin:0;letter-spacing:.2px;font-weight:650}
h1 .dot{display:inline-block;width:9px;height:9px;border-radius:50%;
  background:var(--accent);box-shadow:0 0 12px var(--accent);margin-right:9px}
.sub{color:var(--muted);font-size:12px;margin-top:5px;letter-spacing:.3px}
.badge{font-size:11px;color:var(--muted);border:1px solid var(--line);
  border-radius:999px;padding:5px 10px;background:var(--panel)}
.cards{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin-bottom:16px}
.card{background:linear-gradient(160deg,var(--panel2),var(--panel));border:1px solid var(--line);
  border-radius:12px;padding:13px 15px;min-width:0}
.card .label{font-size:10.5px;color:var(--muted);text-transform:uppercase;letter-spacing:.9px}
.card .value{font-size:24px;font-weight:650;margin-top:6px;font-variant-numeric:tabular-nums}
.card .value small{font-size:11px;color:var(--muted);font-weight:400;margin-left:3px}
.toolbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:13px}
.tab,select,button{background:var(--panel2);color:var(--text);border:1px solid var(--line);
  border-radius:8px;padding:7px 12px;font-size:12px;cursor:pointer}
.tab.active{border-color:var(--accent);color:var(--accent);
  box-shadow:inset 0 0 18px rgba(94,234,212,.08)}
select{padding:6px 9px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px}
.hidden{display:none!important}
.atlas-wrap{position:relative;overflow-x:auto}
canvas{display:block;max-width:100%}
.legend{display:flex;gap:18px;align-items:center;margin:10px 4px 0;color:var(--muted);
  font-size:11px;flex-wrap:wrap}
.swatch{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-2px}
.scale{display:flex;align-items:center;gap:6px}
.scale .bar{width:150px;height:8px;border-radius:4px;
  background:linear-gradient(90deg,#122033,#1d4f6e,#22a3a8,#5eead4,#fbbf24,#fb7185)}
.tooltip{position:fixed;pointer-events:none;background:rgba(8,12,20,.96);
  border:1px solid #33415e;border-radius:8px;padding:9px 11px;font-size:11.5px;
  line-height:1.55;z-index:20;display:none;min-width:180px;box-shadow:0 10px 30px rgba(0,0,0,.5)}
.tooltip b{color:#fff;font-weight:600}
.tooltip .t1{color:var(--l1)} .tooltip .t2{color:var(--l2)} .tooltip .t3{color:var(--l3)}
.foot{margin-top:14px;color:var(--muted);font-size:11px;line-height:1.6}
.bars{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:14px}
.barlist{font-size:11px;color:var(--muted)}
.barlist .row{display:flex;align-items:center;gap:8px;margin:3px 0}
.barlist .name{width:54px;text-align:right;font-variant-numeric:tabular-nums}
.barlist .track{flex:1;display:block;height:9px;background:#121a29;border-radius:4px;overflow:hidden}
.barlist .fill{display:block;height:100%;background:linear-gradient(90deg,#1e6f78,#5eead4)}
.barlist .num{width:46px;font-variant-numeric:tabular-nums}
@media(max-width:900px){.cards{grid-template-columns:repeat(2,1fr)}.bars{grid-template-columns:1fr}}
</style>
</head>
<body>
<header>
  <div>
    <h1><span class="dot"></span>__TITLE__</h1>
    <div class="sub" id="subtitle">Layer × expert activation frequency and L1/L2/L3 residency</div>
  </div>
  <div class="badge" id="metaBadge">cache telemetry</div>
</header>

<div class="cards">
  <div class="card"><div class="label">Activation events</div><div class="value" id="cEvents">—</div></div>
  <div class="card"><div class="label">L1 hit rate</div><div class="value" id="cHit">—</div></div>
  <div class="card"><div class="label">Avg active k</div><div class="value" id="cK">—</div></div>
  <div class="card"><div class="label">Decode steps</div><div class="value" id="cSteps">—</div></div>
  <div class="card"><div class="label">Avg step latency</div><div class="value" id="cMs">—</div></div>
</div>

<div class="toolbar">
  <button class="tab active" data-tab="atlas">Activation Atlas</button>
  <button class="tab" data-tab="timeline">Latency / Hit Timeline</button>
  <select id="colorMode" title="Atlas colour mode">
    <option value="activation">Colour: activations</option>
    <option value="L1">Colour: L1 hits</option>
    <option value="L2">Colour: L2 loads</option>
    <option value="L3">Colour: L3 loads</option>
    <option value="ratio">Colour: L1 hit ratio</option>
  </select>
  <span class="badge" id="hoverBadge">hover a cell for detail</span>
</div>

<div id="atlasPanel" class="panel">
  <div class="atlas-wrap"><canvas id="atlas" height="600"></canvas></div>
  <div class="legend">
    <span class="scale">low <span class="bar"></span> high</span>
    <span><span class="swatch" style="background:#5eead4"></span>L1 resident hit</span>
    <span><span class="swatch" style="background:#60a5fa"></span>L2 load</span>
    <span><span class="swatch" style="background:#a78bfa"></span>L3 load</span>
    <span id="atlasNote"></span>
  </div>
  <div class="bars">
    <div><div class="label" style="font-size:10.5px;color:var(--muted);letter-spacing:.9px;margin-bottom:5px">HOTTEST EXPERTS (all layers)</div>
      <div class="barlist" id="topExperts"></div></div>
    <div><div class="label" style="font-size:10.5px;color:var(--muted);letter-spacing:.9px;margin-bottom:5px">LAYER HIT RATE</div>
      <div class="barlist" id="layerHits"></div></div>
  </div>
</div>

<div id="timelinePanel" class="panel hidden">
  <div class="atlas-wrap"><canvas id="timeline" height="420"></canvas></div>
  <div class="legend">
    <span><span class="swatch" style="background:#5eead4"></span>L1 hit rate %</span>
    <span><span class="swatch" style="background:#fbbf24"></span>step ms/token</span>
    <span><span class="swatch" style="background:#60a5fa"></span>avg active k</span>
  </div>
</div>

<div class="tooltip" id="tip"></div>
<div class="foot">
  Pure Canvas/JS report embedded with the run's telemetry — no external
  dependencies, no network requests. Each atlas cell is one layer × expert pair;
  hover to inspect activation count and tier residency.
</div>

<script>
const DATA = __DATA__;
const $ = (id) => document.getElementById(id);
const tip = $('tip');
const state = {tab:'atlas', mode:'activation'};
const N_L = DATA.num_layers, N_E = DATA.num_experts;
const ACT = DATA.activation;
const TIERS = DATA.tier_hits;

function fmt(n, d=1){ return Number(n).toFixed(d); }
function pct(n){ return fmt(n,1) + '%'; }
function maxOf(mat){ let m=0; for(const row of mat) for(const v of row) if(v>m) m=v; return m; }
function heat(t){ // t in [0,1]
  t = Math.max(0, Math.min(1, t));
  const stops = [[0,[10,17,28]],[0.22,[24,61,92]],[0.45,[28,145,150]],[0.68,[94,234,212]],[0.85,[251,191,36]],[1,[251,113,133]]];
  for(let i=0;i<stops.length-1;i++){
    const [a,ca]=stops[i], [b,cb]=stops[i+1];
    if(t<=b){
      const u=(t-a)/(b-a||1);
      return `rgb(${ca.map((v,j)=>Math.round(v+(cb[j]-v)*u)).join(',')})`;
    }
  }
  return 'rgb(251,113,133)';
}

function initCards(){
  $('cEvents').textContent = DATA.total_events.toLocaleString();
  $('cHit').textContent = pct(DATA.hit_rate);
  $('cK').textContent = fmt(DATA.avg_active_k, 2);
  $('cSteps').textContent = DATA.total_steps.toLocaleString();
  const tl = DATA.timeline;
  const avgMs = tl.length ? tl.reduce((s,x)=>s+x.step_ms,0)/tl.length : 0;
  $('cMs').textContent = fmt(avgMs, 2) + ' ms';
  const m = DATA.meta || {};
  const bits = [];
  if(m.workload) bits.push(m.workload);
  if(m.policy) bits.push('policy ' + m.policy);
  if(m.device) bits.push(m.device);
  if(m.timestamp) bits.push(m.timestamp);
  $('metaBadge').textContent = bits.length ? bits.join(' · ') : 'cache telemetry';
  $('subtitle').textContent = `${N_L} layers × ${N_E} experts · L1 ${pct(DATA.hit_rate)} · ${DATA.total_events.toLocaleString()} activation events`;
}

function setupCanvas(cv, cssHeight){
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(360, cv.parentElement.clientWidth - 2);
  cv.width = Math.floor(width * dpr);
  cv.height = Math.floor(cssHeight * dpr);
  cv.style.width = width + 'px';
  cv.style.height = cssHeight + 'px';
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr,0,0,dpr,0,0);
  return {ctx, width, height: cssHeight};
}

function drawAtlas(){
  const cv = $('atlas');
  const cellH = Math.max(12, Math.min(26, 560 / N_L));
  const H = 54 + N_L * cellH + 34;
  const {ctx, width} = setupCanvas(cv, H);
  ctx.clearRect(0,0,width,H);
  const left = 58, top = 46, right = 18, bottom = 32;
  const gridW = width - left - right;
  const cellW = gridW / N_E;
  const mode = state.mode;
  const maxAct = Math.max(1, maxOf(ACT));
  let maxMode = maxAct;
  if(mode !== 'activation' && mode !== 'ratio') maxMode = Math.max(1, maxOf(TIERS[mode]));

  ctx.fillStyle = '#8494b5'; ctx.font = '11px Segoe UI';
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  const yStep = N_L <= 18 ? 1 : (N_L <= 40 ? 2 : 4);
  for(let l=0;l<N_L;l++){
    if(l % yStep && l !== N_L-1) continue;
    const y = top + l*cellH + cellH/2;
    ctx.fillText('L' + l, left-8, y);
  }
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  const xStep = N_E <= 20 ? 1 : (N_E <= 40 ? 2 : 4);
  for(let e=0;e<N_E;e++){
    if(e % xStep && e !== N_E-1) continue;
    const x = left + e*cellW + cellW/2;
    ctx.fillText(String(e), x, top-15);
  }
  ctx.textAlign = 'left';
  ctx.fillStyle = '#5b6b8c';
  ctx.fillText('expert →', left, 12);

  for(let l=0;l<N_L;l++){
    for(let e=0;e<N_E;e++){
      const a = ACT[l][e] || 0;
      const t1 = (TIERS.L1[l][e]||0), t2=(TIERS.L2[l][e]||0), t3=(TIERS.L3[l][e]||0);
      let t;
      if(mode === 'activation') t = Math.log1p(a)/Math.log1p(maxAct);
      else if(mode === 'ratio') t = (t1+t2+t3) ? t1/(t1+t2+t3) : 0;
      else t = Math.log1p(TIERS[mode][l][e]||0)/Math.log1p(maxMode);
      ctx.fillStyle = a===0 ? '#0d1320' : heat(t);
      const gap = cellW > 10 ? 1.5 : 0.6;
      ctx.fillRect(left+e*cellW+gap, top+l*cellH+gap, Math.max(1,cellW-2*gap), Math.max(1,cellH-2*gap));
      if(mode === 'activation' && t1>0 && a>0){
        const l1r = t1/a;
        ctx.fillStyle = `rgba(94,234,212,${0.12+0.5*l1r})`;
        ctx.fillRect(left+e*cellW+gap, top+l*cellH+cellH-3, Math.max(1,cellW-2*gap), 2);
      }
    }
  }
  $('atlasNote').textContent = mode === 'activation' ? 'teal underline = L1 hit fraction' :
    (mode === 'ratio' ? 'tier L1 / (L1+L2+L3)' : mode + ' load heat');
  drawBars();
}

function drawBars(){
  const experts = [];
  for(let e=0;e<N_E;e++){
    let a=0, l1=0;
    for(let l=0;l<N_L;l++){ a += ACT[l][e]||0; l1 += TIERS.L1[l][e]||0; }
    experts.push({e,a,l1});
  }
  experts.sort((x,y)=>y.a-x.a);
  const maxA = Math.max(1, experts[0]?.a || 1);
  $('topExperts').innerHTML = experts.slice(0,8).map(o=>{
    const w = 100*o.a/maxA;
    return `<div class="row"><span class="name">E${o.e}</span><span class="track"><span class="fill" style="width:${w}%"></span></span><span class="num">${o.a.toLocaleString()}</span></div>`;
  }).join('');
  const maxL = Math.max(1, ...DATA.layer_totals);
  $('layerHits').innerHTML = DATA.layer_hit_rate.map((hr,l)=>
    `<div class="row"><span class="name">L${l}</span><span class="track"><span class="fill" style="width:${Math.max(1,hr)}%"></span></span><span class="num">${hr.toFixed(0)}%</span></div>`
  ).join('');
}

function drawTimeline(){
  const cv = $('timeline');
  const {ctx, width} = setupCanvas(cv, 420);
  const H = 420;
  ctx.clearRect(0,0,width,H);
  const left=56, right=58, top=32, bottom=52;
  const W = width-left-right, Hh = H-top-bottom;
  const tl = DATA.timeline;
  $('timelinePanel').dataset.ready = '1';
  if(!tl.length){
    ctx.fillStyle='#8494b5'; ctx.font='13px Segoe UI'; ctx.textAlign='center';
    ctx.fillText('No timeline data recorded', width/2, H/2);
    return;
  }
  const maxMs = Math.max(0.001, ...tl.map(x=>x.step_ms));
  const maxK = Math.max(1, ...tl.map(x=>x.avg_active_k));
  const n = tl.length;
  const X = i => left + (n===1 ? W/2 : W*i/(n-1));
  const Yhr = v => top + Hh*(1-v/100);
  const Yms = v => top + Hh*(1-v/maxMs);
  const Yk = v => top + Hh*(1-v/maxK);

  // grid
  ctx.strokeStyle='#1a2438'; ctx.lineWidth=1; ctx.font='10.5px Segoe UI'; ctx.fillStyle='#6f80a2';
  ctx.textAlign='right'; ctx.textBaseline='middle';
  for(let i=0;i<=4;i++){
    const y = top + Hh*i/4;
    ctx.beginPath(); ctx.moveTo(left,y); ctx.lineTo(left+W,y); ctx.stroke();
    ctx.fillText((100*(1-i/4)).toFixed(0)+'%', left-9, y);
  }
  ctx.textAlign='left';
  for(let i=0;i<=4;i++){
    const y = top + Hh*i/4;
    ctx.fillText(fmt(maxMs*(1-i/4),1)+' ms', left+W+8, y);
  }
  ctx.textAlign='center'; ctx.textBaseline='top';
  const stepEvery = Math.max(1, Math.ceil(n/10));
  tl.forEach((s,i)=>{ if(i%stepEvery && i!==n-1) return; ctx.fillText(String(s.step), X(i), top+Hh+10); });
  ctx.fillText('step →', left+W/2, top+Hh+30);

  function line(fn, color, widthPx, alpha=1){
    ctx.beginPath(); ctx.lineWidth=widthPx; ctx.strokeStyle=color; ctx.globalAlpha=alpha;
    tl.forEach((s,i)=>{ const x=X(i), y=fn(s); i?ctx.lineTo(x,y):ctx.moveTo(x,y); });
    ctx.stroke(); ctx.globalAlpha=1;
  }
  line(s=>Yhr(s.hit_rate), '#5eead4', 2.2);
  line(s=>Yms(s.step_ms), '#fbbf24', 1.8, .95);
  line(s=>Yk(s.avg_active_k), '#60a5fa', 1.4, .85);

  // points for hit rate
  ctx.fillStyle='#5eead4';
  tl.forEach((s,i)=>{ if(i%Math.max(1,Math.ceil(n/80))===0){ ctx.beginPath(); ctx.arc(X(i),Yhr(s.hit_rate),1.7,0,Math.PI*2); ctx.fill(); } });

  cv._tl = {left, top, W, Hh, X, Yhr, Yms, n, tl};
}

function hitTest(ev){
  const cv = $('atlas');
  const r = cv.getBoundingClientRect();
  const x = ev.clientX - r.left, y = ev.clientY - r.top;
  const left=58, top=46, right=18;
  const cellW = (r.width-left-right)/N_E;
  const cellH = Math.max(12, Math.min(26, 560/N_L));
  const e = Math.floor((x-left)/cellW), l = Math.floor((y-top)/cellH);
  if(l<0||l>=N_L||e<0||e>=N_E||x<left||y<top) return null;
  return {l,e};
}

function showTip(ev, l, e){
  const a = ACT[l][e]||0, t1=TIERS.L1[l][e]||0, t2=TIERS.L2[l][e]||0, t3=TIERS.L3[l][e]||0;
  const rate = a ? (100*t1/a) : 0;
  tip.innerHTML = `<b>Layer ${l} · Expert ${e}</b><br>
    activations <b>${a.toLocaleString()}</b><br>
    <span class="t1">L1 ${t1.toLocaleString()}</span> ·
    <span class="t2">L2 ${t2.toLocaleString()}</span> ·
    <span class="t3">L3 ${t3.toLocaleString()}</span><br>
    L1 share <b>${rate.toFixed(1)}%</b>`;
  tip.style.display='block';
  const pad=14;
  let x=ev.clientX+pad, y=ev.clientY+pad;
  if(x+230>window.innerWidth) x=ev.clientX-235;
  if(y+120>window.innerHeight) y=ev.clientY-125;
  tip.style.left=x+'px'; tip.style.top=y+'px';
}

$('atlas').addEventListener('mousemove', ev=>{
  if(state.tab!=='atlas') return;
  const hit = hitTest(ev);
  if(!hit){ tip.style.display='none'; return; }
  showTip(ev, hit.l, hit.e);
  const a=ACT[hit.l][hit.e]||0;
  $('hoverBadge').textContent = `L${hit.l} E${hit.e} · ${a} activations`;
});
$('atlas').addEventListener('mouseleave', ()=>{ tip.style.display='none'; });

$('timeline').addEventListener('mousemove', ev=>{
  const cv=$('timeline');
  if(!cv._tl) return;
  const r=cv.getBoundingClientRect(), x=ev.clientX-r.left;
  const t=cv._tl;
  let idx=Math.round((x-t.left)/t.W*(t.n-1));
  idx=Math.max(0,Math.min(t.n-1,idx));
  const s=t.tl[idx];
  tip.innerHTML=`<b>Step ${s.step}</b><br>hit rate <b>${s.hit_rate.toFixed(1)}%</b><br>
    ${s.step_ms.toFixed(2)} ms/token · k=${s.avg_active_k.toFixed(2)}<br>
    accesses ${s.accesses} · transfers ${s.transfer_ms.toFixed(2)} ms`;
  tip.style.display='block';
  const pad=14; let px=ev.clientX+pad, py=ev.clientY+pad;
  if(px+230>window.innerWidth) px=ev.clientX-235;
  if(py+110>window.innerHeight) py=ev.clientY-115;
  tip.style.left=px+'px'; tip.style.top=py+'px';
  drawTimeline();
  const ctx=cv.getContext('2d'), dpr=window.devicePixelRatio||1;
  ctx.strokeStyle='#ffffff55'; ctx.lineWidth=1;
  ctx.beginPath(); ctx.moveTo(t.X(idx),t.top); ctx.lineTo(t.X(idx),t.top+t.Hh); ctx.stroke();
  ctx.fillStyle='#fff';
  ctx.beginPath(); ctx.arc(t.X(idx), t.Yhr(s.hit_rate), 3.5, 0, Math.PI*2); ctx.fill();
});
$('timeline').addEventListener('mouseleave', ()=>{ tip.style.display='none'; drawTimeline(); });

document.querySelectorAll('.tab').forEach(btn=>{
  btn.addEventListener('click', ()=>{
    document.querySelectorAll('.tab').forEach(b=>b.classList.remove('active'));
    btn.classList.add('active');
    state.tab = btn.dataset.tab;
    $('atlasPanel').classList.toggle('hidden', state.tab!=='atlas');
    $('timelinePanel').classList.toggle('hidden', state.tab!=='timeline');
    tip.style.display='none';
    if(state.tab==='atlas') drawAtlas(); else drawTimeline();
  });
});
$('colorMode').addEventListener('change', e=>{ state.mode=e.target.value; drawAtlas(); });
let resizeTimer=null;
window.addEventListener('resize', ()=>{
  clearTimeout(resizeTimer);
  resizeTimer=setTimeout(()=>{ if(state.tab==='atlas') drawAtlas(); else drawTimeline(); }, 120);
});

initCards();
drawAtlas();
drawTimeline();
</script>
</body>
</html>
"""
