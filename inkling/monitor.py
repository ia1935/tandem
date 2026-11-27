"""Request tracking, logging and the live status page served at GET / (and /stats as JSON).

Log lines go to stdout (llama-swap shows them in its Logs view) and to an in-memory tail for the page.
All times are wall clock. Per request: queue wait = submit -> slot, prefill rate = prompt / (slot -> first
token), decode rate = (generated - 1) / (first token -> done). Aggregate rates use a sliding 5 s window.
"""
import collections
import threading
import time

import torch

WINDOW = 5.0


class Monitor:
    def __init__(self, log_lines=400, history=200):
        self.lock = threading.Lock()
        self.logs = collections.deque(maxlen=log_lines)
        self.done = collections.deque(maxlen=history)
        self.active = {}
        self.ev = collections.deque()          # (t, "prefill" | "decode", tokens)
        self.t_start = time.time()
        self.totals = {"requests": 0, "prompt_tokens": 0, "generated_tokens": 0, "errors": 0}
        self._last_tick = 0.0

    # ---- logging --------------------------------------------------------------------------------------------
    def log(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with self.lock:
            self.logs.append(line)

    # ---- request lifecycle (called by the engine) --------------------------------------------------------------
    def queued(self, r):
        with self.lock:
            self.active[r.rid] = r
            self.totals["requests"] += 1
        self.log(f"[{r.rid}] queued  from={r.client} prompt={len(r.ids)} max_tokens={r.max_tokens} "
                 f"stream={r.stream} temp={r.temperature}")

    def admitted(self, r):
        r.t_admit = time.time()
        self.log(f"[{r.rid}] slot {r.slot} (waited {r.t_admit - r.t0:.2f}s)")

    def prefill_chunk(self, n):
        self._event("prefill", n)

    def prefill_done(self, r):
        dt = max(1e-6, time.time() - (r.t_admit or r.t0))
        r.prefill_tps = len(r.ids) / dt
        self.log(f"[{r.rid}] prefill {len(r.ids)} tok in {dt:.2f}s = {r.prefill_tps:.0f} tok/s")

    def decode_step(self, n):
        self._event("decode", n)

    def finished(self, r, reason):
        now = time.time()
        r.t_done = now
        gen = max(0, r.generated - 1)
        dd = now - (r.t_first or now)
        r.decode_tps = gen / dd if gen and dd > 0 else 0.0
        with self.lock:
            self.active.pop(r.rid, None)
            self.done.appendleft(self._row(r, reason))
            self.totals["prompt_tokens"] += len(r.ids)
            self.totals["generated_tokens"] += r.generated
        ttft = (r.t_first - r.t0) if r.t_first else float("nan")
        self.log(f"[{r.rid}] done    {reason}: gen={r.generated} decode={r.decode_tps:.1f} tok/s "
                 f"ttft={ttft:.2f}s total={now - r.t0:.2f}s")

    def error(self, rid, msg):
        with self.lock:
            self.totals["errors"] += 1
        self.log(f"[{rid}] error   {msg}")

    # ---- periodic summary while busy ---------------------------------------------------------------------------
    def tick(self, engine, every=10.0):
        now = time.time()
        if now - self._last_tick < every or not engine.active:
            return
        self._last_tick = now
        p, d = self.rates()
        pre = sum(1 for r in engine.active if r.done_prefill < len(r.ids))
        used = sum(engine.reserved.values()) / engine.pool.n_pages
        self.log(f"status  active={len(engine.active)} (prefill {pre}, decode {len(engine.active) - pre}) "
                 f"waiting={engine.waiting.qsize()} prefill={p:.0f} tok/s decode={d:.1f} tok/s "
                 f"pool={used:.0%} reserved")

    # ---- numbers ---------------------------------------------------------------------------------------------
    def _event(self, kind, n):
        now = time.time()
        with self.lock:
            self.ev.append((now, kind, n))
            while self.ev and self.ev[0][0] < now - WINDOW:
                self.ev.popleft()

    def rates(self):
        now = time.time()
        with self.lock:
            ev = [e for e in self.ev if e[0] >= now - WINDOW]
        p = sum(n for _, k, n in ev if k == "prefill") / WINDOW
        d = sum(n for _, k, n in ev if k == "decode") / WINDOW
        return p, d

    @staticmethod
    def _row(r, reason=None):
        now = time.time()
        phase = reason or ("queued" if r.slot is None else
                           "prefill" if r.done_prefill < len(r.ids) else "decode")
        gen = max(0, r.generated - 1)
        dd = (r.t_done or now) - (r.t_first or now)
        return {"id": r.rid, "client": r.client, "slot": r.slot, "phase": phase,
                "started": time.strftime("%H:%M:%S", time.localtime(r.t0)),
                "prompt": len(r.ids), "prefilled": r.done_prefill, "generated": r.generated,
                "max_tokens": r.max_tokens, "stream": r.stream,
                "queue_s": round(((r.t_admit or now) - r.t0), 2),
                "ttft_s": round(r.t_first - r.t0, 2) if r.t_first else None,
                "prefill_tps": round(r.prefill_tps, 1) if r.prefill_tps else None,
                "decode_tps": round(r.decode_tps if reason else (gen / dd if gen and dd > 0 else 0), 1),
                "elapsed_s": round((r.t_done or now) - r.t0, 2)}

    def snapshot(self, engine):
        p, d = self.rates()
        gpus = []
        for dev in engine.devs:
            free, total = torch.cuda.mem_get_info(dev)
            gpus.append({"device": str(dev), "name": torch.cuda.get_device_name(dev),
                         "used_gib": round((total - free) / 2**30, 2), "total_gib": round(total / 2**30, 2)})
        mem = {}
        try:
            for line in open("/proc/meminfo"):
                k, v = line.split(":")
                if k in ("MemTotal", "MemAvailable"):
                    mem[k] = round(int(v.split()[0]) / 2**20, 1)
        except OSError:
            pass
        with self.lock:
            active = [self._row(r) for r in self.active.values()]
            done = list(self.done)
            logs = list(self.logs)[-150:]
            totals = dict(self.totals)
        a = engine.a
        reserved = sum(engine.reserved.values())
        return {"model": "inkling-2-mini", "uptime_s": round(time.time() - self.t_start),
                "config": {"slots": a.slots, "pool_tokens": engine.pool.tokens, "kv": a.kv, "gpu_ctx": a.gpu_ctx,
                           "chunk": a.chunk, "graphs": a.graphs, "max_model_len": a.max_model_len},
                "rates": {"prefill_tps": round(p, 1), "decode_tps": round(d, 1), "window_s": WINDOW},
                "pool": {"pages": engine.pool.n_pages, "reserved_pages": reserved, "page_tokens": engine.pool.page,
                         "free_tokens": (engine.pool.n_pages - reserved) * engine.pool.page},
                "slots_busy": sum(bool(b) for b in engine.st.busy), "waiting": engine.waiting.qsize(),
                "gpus": gpus, "ram_gib": mem, "totals": totals, "active": active, "recent": done, "logs": logs}


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Inkling 2 Mini - engine status</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font:13px/1.4 ui-monospace,Menlo,Consolas,monospace;background:#0e1116;color:#d6dde6;margin:0;padding:16px}
h1{font-size:16px;margin:0 0 12px}h2{font-size:13px;margin:18px 0 6px;color:#8fa3b8;text-transform:uppercase}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px}
.card{background:#161b22;border:1px solid #263040;border-radius:6px;padding:10px}
.big{font-size:22px;color:#fff}.dim{color:#7d8b99}
.bar{height:8px;background:#263040;border-radius:4px;overflow:hidden;margin-top:6px}
.bar>div{height:100%;background:#3fb950}
table{width:100%;border-collapse:collapse}td,th{padding:3px 6px;text-align:right;border-bottom:1px solid #1f2733;white-space:nowrap}
th{color:#8fa3b8;font-weight:normal}td:first-child,th:first-child{text-align:left}
.prefill{color:#d29922}.decode{color:#3fb950}.queued{color:#8fa3b8}.stop{color:#d6dde6}.length{color:#d29922}.cancelled{color:#f85149}
#logs{background:#0a0d12;border:1px solid #263040;border-radius:6px;padding:8px;height:260px;overflow:auto;white-space:pre}
canvas{width:100%;height:60px}
</style></head><body>
<h1>Inkling 2 Mini <span class="dim" id="sub"></span></h1>
<div class="grid">
 <div class="card"><div class="dim">prefill (5 s)</div><div class="big" id="pre">-</div><canvas id="cp"></canvas></div>
 <div class="card"><div class="dim">decode, all streams (5 s)</div><div class="big" id="dec">-</div><canvas id="cd"></canvas></div>
 <div class="card"><div class="dim">streams</div><div class="big" id="slots">-</div><div class="dim" id="wait"></div></div>
 <div class="card"><div class="dim">KV pool reserved</div><div class="big" id="pool">-</div><div class="bar"><div id="poolb"></div></div></div>
 <div class="card" id="gpus"></div>
 <div class="card"><div class="dim">totals</div><div id="tot"></div></div>
</div>
<h2>Active requests</h2><table id="act"></table>
<h2>Recent requests</h2><table id="rec"></table>
<h2>Log</h2><div id="logs"></div>
<script>
const H={p:[],d:[]};
function spark(id,a,col){const c=document.getElementById(id),w=c.width=c.clientWidth,h=c.height=60,x=c.getContext('2d');
 const m=Math.max(1,...a);x.strokeStyle=col;x.beginPath();a.forEach((v,i)=>{const X=i*w/119,Y=h-2-v/m*(h-6);i?x.lineTo(X,Y):x.moveTo(X,Y)});x.stroke();}
const f=(v,d=1)=>v==null?'-':Number(v).toFixed(d);
function table(id,rows,cols){document.getElementById(id).innerHTML='<tr>'+cols.map(c=>'<th>'+c[0]+'</th>').join('')+'</tr>'+
 (rows.length?rows.map(r=>'<tr>'+cols.map(c=>'<td'+(c[0]=='phase'?' class="'+r.phase+'"':'')+'>'+c[1](r)+'</td>').join('')+'</tr>').join(''):'<tr><td class="dim">none</td></tr>');}
const COLS=[['id',r=>r.id],['started',r=>r.started],['client',r=>r.client],['phase',r=>r.phase],['slot',r=>r.slot??'-'],
 ['prompt',r=>r.prefilled<r.prompt&&r.phase=='prefill'?r.prefilled+'/'+r.prompt:r.prompt],['gen',r=>r.generated+'/'+r.max_tokens],
 ['queue s',r=>f(r.queue_s,2)],['ttft s',r=>f(r.ttft_s,2)],['prefill tok/s',r=>f(r.prefill_tps,0)],['decode tok/s',r=>f(r.decode_tps)],['elapsed s',r=>f(r.elapsed_s,1)]];
async function tick(){try{const s=await (await fetch('stats',{cache:'no-store'})).json();
 H.p.push(s.rates.prefill_tps);H.d.push(s.rates.decode_tps);if(H.p.length>120){H.p.shift();H.d.shift();}
 sub.textContent=`up ${Math.floor(s.uptime_s/60)} min | ${s.config.slots} slots | pool ${(s.config.pool_tokens/1e6).toFixed(2)}M tok ${s.config.kv} | gpu_ctx ${s.config.gpu_ctx} | graphs ${s.config.graphs}`;
 pre.textContent=f(s.rates.prefill_tps,0)+' tok/s';dec.textContent=f(s.rates.decode_tps)+' tok/s';spark('cp',H.p,'#d29922');spark('cd',H.d,'#3fb950');
 slots.textContent=s.slots_busy+' / '+s.config.slots+' busy';wait.textContent=s.waiting+' waiting';
 const pr=s.pool.reserved_pages/s.pool.pages;pool.textContent=(pr*100).toFixed(1)+'%';poolb.style.width=(pr*100)+'%';
 document.getElementById('pool').title=s.pool.free_tokens+' tokens free';
 gpus.innerHTML=s.gpus.map(g=>`<div class="dim">${g.device} ${g.name}</div><div>${g.used_gib} / ${g.total_gib} GiB</div><div class="bar"><div style="width:${100*g.used_gib/g.total_gib}%"></div></div>`).join('')+
  (s.ram_gib.MemTotal?`<div class="dim" style="margin-top:6px">RAM ${(s.ram_gib.MemTotal-s.ram_gib.MemAvailable).toFixed(1)} / ${s.ram_gib.MemTotal} GiB</div>`:'');
 tot.innerHTML=`requests ${s.totals.requests}<br>prompt tok ${s.totals.prompt_tokens}<br>generated ${s.totals.generated_tokens}<br>errors ${s.totals.errors}`;
 table('act',s.active,COLS);table('rec',s.recent,COLS);
 const L=document.getElementById('logs'),stick=L.scrollTop+L.clientHeight>=L.scrollHeight-5;L.textContent=s.logs.join('\n');if(stick)L.scrollTop=L.scrollHeight;
}catch(e){sub.textContent='(disconnected: '+e+')';}}
tick();setInterval(tick,1000);
</script></body></html>"""
