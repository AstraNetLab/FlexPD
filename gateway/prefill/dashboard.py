"""
PrefillGateway Dashboard UI
提供网页监控界面，包含延迟表、实例状态表、请求表（底部带分页），实例详情支持实时曲线图
支持浅色/深色主题切换（默认浅色）
"""
import time
from dataclasses import asdict
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Prefill Gateway Dashboard</title>
<style>
:root {
  --bg: #f5f7fa; --card-bg: #ffffff; --text: #1a202c; --text-muted: #718096;
  --border: #e2e8f0; --accent: #3182ce; --accent2: #38a169; --warn: #d69e2e;
  --danger: #e53e3e; --hover: #edf2f7; --chart-bg: #ffffff; --grid: #e2e8f0;
}
[data-theme="dark"] {
  --bg: #1a1a2e; --card-bg: #16213e; --text: #e0e0e0; --text-muted: #a0aec0;
  --border: #2a2a4a; --accent: #4fc3f7; --accent2: #81c784; --warn: #ffb74d;
  --danger: #e57373; --hover: #1e2a4a; --chart-bg: #0d1117; --grid: #1e2a4a;
}
* { box-sizing: border-box; }
body { font-family: 'Consolas','Monaco',monospace; margin: 0; padding: 20px; background: var(--bg); color: var(--text); transition: background 0.2s, color 0.2s; }
h1 { color: var(--accent); margin-bottom: 10px; display: inline-block; }
.theme-toggle { float: right; padding: 6px 14px; background: var(--card-bg); border: 1px solid var(--border); color: var(--text); border-radius: 6px; cursor: pointer; font-size: 13px; }
.theme-toggle:hover { background: var(--hover); }
h2 { color: var(--accent2); margin-top: 30px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }
.summary { display:flex; gap:20px; margin:10px 0 20px; flex-wrap:wrap; }
.summary .card { background:var(--card-bg); padding:12px 20px; border-radius:8px; border:1px solid var(--border); }
.summary .num { font-size:28px; font-weight:bold; color: var(--text); }
.summary .label { font-size:12px; color: var(--text-muted); }
table { width:100%; border-collapse:collapse; margin:8px 0; }
th, td { padding:8px 10px; text-align:left; border-bottom:1px solid var(--border); font-size:13px; }
th { color: var(--accent); cursor:default; }
td.clickable { cursor:pointer; }
tr.data-row:hover { background: var(--hover); }
.detail-row td { background:var(--card-bg); padding:15px; }
.detail-row { display:none; }
.detail-row.open { display:table-row; }
pre { white-space:pre-wrap; word-break:break-all; margin:0; font-size:12px; line-height:1.5; }
.chart-container { margin-top:10px; }
canvas { border:1px solid var(--border); border-radius:4px; background: var(--chart-bg); }
.alive { color: var(--accent2); }
.dead { color: var(--danger); }
.empty-hint { color: var(--text-muted); padding:20px; text-align:center; }
.pagination { display:flex; gap:10px; align-items:center; margin:10px 0; padding:8px 12px; background:var(--card-bg); border:1px solid var(--border); border-radius:6px; flex-wrap:wrap; }
.pagination button { padding:4px 12px; background:var(--card-bg); border:1px solid var(--border); color:var(--text); border-radius:4px; cursor:pointer; font-size:13px; }
.pagination button:hover:not(:disabled) { background:var(--hover); }
.pagination button:disabled { opacity:0.5; cursor:not-allowed; }
.pagination input, .pagination select { padding:4px 6px; background:var(--card-bg); border:1px solid var(--border); color:var(--text); border-radius:4px; font-size:13px; }
.page-info { margin-left:auto; color: var(--text-muted); font-size:12px; }
</style>
</head>
<body>
<h1>Prefill Gateway Dashboard</h1>
<button class="theme-toggle" id="theme-btn" onclick="toggleTheme()">🌙 深色</button>
<div class="summary">
  <div class="card"><div class="num" id="task-count">0</div><div class="label">请求总数</div></div>
  <div class="card"><div class="num" id="pool-count">0</div><div class="label">Decode 池数</div></div>
  <div class="card"><div class="num" id="instance-count">0</div><div class="label">实例总数</div></div>
  <div class="card"><div class="num" id="alive-count">0</div><div class="label">在线实例</div></div>
</div>

<h2>延迟表 (Decode Pools)</h2>
<table>
  <thead><tr><th>Pool ID</th><th>IP</th><th>Port</th><th>延迟 (ms)</th></tr></thead>
  <tbody id="latency-body"></tbody>
</table>

<h2>实例状态表 (Instances)</h2>
<table>
  <thead><tr><th>Instance ID</th><th>IP</th><th>Port</th><th>输入吞吐(tokens/s)</th><th>KV缓存(%)</th><th>请求(R/W)</th><th>状态</th></tr></thead>
  <tbody id="instances-body"></tbody>
</table>

<h2>请求表 (Tasks)</h2>
<div class="pagination">
  <button id="prev-btn" onclick="prevPage()">上一页</button>
  <span>第 <input type="number" id="page-input" value="1" min="1" style="width:55px" onchange="jumpPage()"> / <span id="total-pages">1</span> 页</span>
  <button id="next-btn" onclick="nextPage()">下一页</button>
  <span class="page-info">共 <span id="task-total">0</span> 条，每页
    <select id="page-size" onchange="changePageSize()">
      <option value="10">10</option>
      <option value="20" selected>20</option>
      <option value="50">50</option>
      <option value="100">100</option>
    </select> 条
  </span>
</div>
<table>
  <thead><tr><th>Task ID</th><th>User IP</th><th>Identifier</th><th>Prefill 实例</th><th>Decode 池</th><th>状态</th></tr></thead>
  <tbody id="tasks-body"></tbody>
</table>

<script>
const REFRESH = 2000;
const chartTimers = {};
var taskPage = 1;
var taskPageSize = 20;
var taskTotal = 0;

function fmtTime(ts) {
  if (!ts) return '-';
  return new Date(ts * 1000).toLocaleTimeString('zh-CN');
}
function fmtPct(v) { return (v * 100).toFixed(1) + '%'; }
function fmtNum(v, d) { d = d == null ? 1 : d; return (v == null ? 0 : v).toFixed(d); }
function shortHex(h, n) { n = n || 20; return h ? h.substring(0, n) + '...' : '-'; }

// ---- 主题切换 ----
function getTheme() { return localStorage.getItem('flexpd-theme') || 'light'; }
function applyTheme(t) {
  document.documentElement.setAttribute('data-theme', t);
  var btn = document.getElementById('theme-btn');
  btn.textContent = t === 'dark' ? '☀️ 浅色' : '🌙 深色';
}
function toggleTheme() {
  var t = getTheme() === 'dark' ? 'light' : 'dark';
  localStorage.setItem('flexpd-theme', t);
  applyTheme(t);
}
applyTheme(getTheme());

// ---- 请求表（分页） ----
async function loadTasks() {
  try {
    const resp = await fetch('/ui/api/tasks?page=' + taskPage + '&page_size=' + taskPageSize);
    const data = await resp.json();
    taskTotal = data.total;
    var totalPages = Math.max(1, Math.ceil(taskTotal / taskPageSize));
    if (taskPage > totalPages) { taskPage = totalPages; return loadTasks(); }
    document.getElementById('task-count').textContent = taskTotal;
    document.getElementById('task-total').textContent = taskTotal;
    document.getElementById('total-pages').textContent = totalPages;
    document.getElementById('page-input').value = taskPage;
    document.getElementById('page-input').max = totalPages;
    document.getElementById('prev-btn').disabled = taskPage <= 1;
    document.getElementById('next-btn').disabled = taskPage >= totalPages;
    const body = document.getElementById('tasks-body');
    const openSet = new Set();
    body.querySelectorAll('.detail-row.open').forEach(function(r) { openSet.add(r.dataset.tid); });
    body.innerHTML = '';
    if (data.tasks.length === 0) { body.innerHTML = '<tr><td colspan="6" class="empty-hint">暂无请求</td></tr>'; return; }
    data.tasks.forEach(function(t) {
      var r = body.insertRow(); r.className = 'data-row';
      var stClass = t.status === 'decode_forwarded' ? 'alive' : (t.status === 'prefill_failed' ? 'dead' : '');
      r.innerHTML = '<td class="clickable">' + t.task_id + '</td><td>' + t.user_ip + '</td><td title="' + t.identifier_hex + '">' + shortHex(t.identifier_hex) + '</td><td>' + (t.prefill_instance_ip||'-') + ':' + (t.prefill_instance_port||'-') + '</td><td>' + (t.decode_pool_ip||'-') + ':' + (t.decode_pool_port||'-') + '</td><td class="' + stClass + '">' + (t.status||'-') + '</td>';
      var dr = body.insertRow(); dr.className = 'detail-row' + (openSet.has(String(t.task_id))?' open':''); dr.dataset.tid = t.task_id;
      var dc = dr.insertCell(); dc.colSpan = 6;
      dc.innerHTML = '<pre>' + JSON.stringify(t, null, 2) + '</pre>';
      r.onclick = function() { dr.classList.toggle('open'); };
    });
  } catch(e) { console.error('loadTasks', e); }
}
function prevPage() { if (taskPage > 1) { taskPage--; loadTasks(); } }
function nextPage() { var tp = Math.max(1, Math.ceil(taskTotal / taskPageSize)); if (taskPage < tp) { taskPage++; loadTasks(); } }
function jumpPage() { var v = parseInt(document.getElementById('page-input').value) || 1; var tp = Math.max(1, Math.ceil(taskTotal / taskPageSize)); taskPage = Math.max(1, Math.min(tp, v)); loadTasks(); }
function changePageSize() { taskPageSize = parseInt(document.getElementById('page-size').value); taskPage = 1; loadTasks(); }

// ---- 延迟表 ----
async function loadLatency() {
  try {
    const resp = await fetch('/ui/api/decode_pools');
    const data = await resp.json();
    document.getElementById('pool-count').textContent = data.pools.length;
    const body = document.getElementById('latency-body');
    const openSet = new Set();
    body.querySelectorAll('.detail-row.open').forEach(function(r) { openSet.add(r.dataset.pid); });
    body.innerHTML = '';
    if (data.pools.length === 0) { body.innerHTML = '<tr><td colspan="4" class="empty-hint">暂无 Decode 池</td></tr>'; return; }
    data.pools.forEach(function(p) {
      var r = body.insertRow(); r.className = 'data-row';
      var latStr = p.latency < 0 ? '<span class="dead">不可达</span>' : p.latency.toFixed(1);
      r.innerHTML = '<td class="clickable">' + p.decode_pool_id + '</td><td>' + p.ip + '</td><td>' + p.port + '</td><td>' + latStr + '</td>';
      var dr = body.insertRow(); dr.className = 'detail-row' + (openSet.has(String(p.decode_pool_id))?' open':''); dr.dataset.pid = p.decode_pool_id;
      var dc = dr.insertCell(); dc.colSpan = 4;
      dc.innerHTML = '<pre>' + JSON.stringify(p, null, 2) + '</pre>';
      r.onclick = function() { dr.classList.toggle('open'); };
    });
  } catch(e) { console.error('loadLatency', e); }
}

// ---- 实例状态表 ----
async function loadInstances() {
  try {
    Object.keys(chartTimers).forEach(function(iid) { stopChart(iid); });
    const resp = await fetch('/ui/api/instances');
    const data = await resp.json();
    document.getElementById('instance-count').textContent = data.instances.length;
    document.getElementById('alive-count').textContent = data.instances.filter(function(i){return i.alive}).length;
    const body = document.getElementById('instances-body');
    const openSet = new Set();
    body.querySelectorAll('.detail-row.open').forEach(function(r) { openSet.add(r.dataset.iid); });
    body.innerHTML = '';
    if (data.instances.length === 0) { body.innerHTML = '<tr><td colspan="7" class="empty-hint">暂无实例</td></tr>'; return; }
    data.instances.forEach(function(i) {
      var r = body.insertRow(); r.className = 'data-row';
      var st = i.alive ? '<span class="alive">在线</span>' : '<span class="dead">离线</span>';
      r.innerHTML = '<td class="clickable">' + i.instance_id + '</td><td>' + i.ip + '</td><td>' + i.port + '</td><td>' + fmtNum(i.prompt_tps, 1) + '</td><td>' + fmtNum(i.kv_cache_usage, 1) + '</td><td>' + (i.running_reqs|0) + '/' + (i.waiting_reqs|0) + '</td><td>' + st + '</td>';
      var dr = body.insertRow(); dr.className = 'detail-row' + (openSet.has(String(i.instance_id))?' open':''); dr.dataset.iid = i.instance_id;
      var dc = dr.insertCell(); dc.colSpan = 7;
      dc.innerHTML = '<div><strong>Instance ' + i.instance_id + ' (' + i.ip + ':' + i.port + ')</strong></div>' +
        '<div style="margin-top:6px">输入吞吐: ' + fmtNum(i.prompt_tps, 1) + ' tokens/s | 输出吞吐: ' + fmtNum(i.gen_tps, 1) + ' tokens/s | KV缓存: ' + fmtNum(i.kv_cache_usage, 1) + '% | 请求(r/w): ' + (i.running_reqs|0) + '/' + (i.waiting_reqs|0) + '</div>' +
        '<div>最后心跳: ' + fmtTime(i.last_heartbeat) + '</div>' +
        '<div class="chart-container"><canvas id="chart-' + i.instance_id + '" width="640" height="240"></canvas></div>';
      r.onclick = function() {
        dr.classList.toggle('open');
        if (dr.classList.contains('open')) startChart(i.instance_id);
        else stopChart(i.instance_id);
      };
      if (openSet.has(String(i.instance_id))) startChart(i.instance_id);
    });
  } catch(e) { console.error('loadInstances', e); }
}

// ---- 曲线图 ----
function startChart(iid) {
  if (chartTimers[iid]) return;
  var canvas = document.getElementById('chart-' + iid);
  if (!canvas) return;
  var ctx = canvas.getContext('2d');
  async function fetchAndDraw() {
    var c = document.getElementById('chart-' + iid);
    if (!c) { stopChart(iid); return; }
    try {
      const resp = await fetch('/ui/api/instances/' + iid + '/history');
      const data = await resp.json();
      drawChart(ctx, canvas.width, canvas.height, data.history || []);
    } catch(e) { console.error('chart fetch', e); }
  }
  fetchAndDraw();
  chartTimers[iid] = setInterval(fetchAndDraw, REFRESH);
}
function stopChart(iid) { if (chartTimers[iid]) { clearInterval(chartTimers[iid]); delete chartTimers[iid]; } }

function getThemeColors() {
  var isDark = getTheme() === 'dark';
  return {
    bg: isDark ? '#0d1117' : '#ffffff',
    grid: isDark ? '#1e2a4a' : '#e2e8f0',
    text: isDark ? '#a0aec0' : '#718096',
    compute: isDark ? '#4fc3f7' : '#3182ce',
    nic: isDark ? '#81c784' : '#38a169',
    bw: isDark ? '#ffb74d' : '#d69e2e',
  };
}
function drawChart(ctx, w, h, history) {
  var colors = getThemeColors();
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = colors.bg; ctx.fillRect(0, 0, w, h);
  var pad = { l:50, r:20, t:30, b:30 };
  var cw = w - pad.l - pad.r, ch = h - pad.t - pad.b;
  ctx.strokeStyle = colors.grid; ctx.lineWidth = 0.5;
  for (var i = 0; i <= 4; i++) { var y = pad.t + (ch/4)*i; ctx.beginPath(); ctx.moveTo(pad.l,y); ctx.lineTo(pad.l+cw,y); ctx.stroke(); }
  ctx.fillStyle = colors.text; ctx.font = '10px monospace'; ctx.textAlign = 'right';
  ['100%','75%','50%','25%','0%'].forEach(function(label, i) { ctx.fillText(label, pad.l-5, pad.t + (ch/4)*i + 3); });
  var metrics = [
    {key:'prompt_tps', color: colors.compute, label:'输入吞吐'},
    {key:'kv_cache_usage', color: colors.nic, label:'KV缓存(%)'},
    {key:'effective_reqs', color: colors.bw, label:'请求(r+w)'},
  ];
  ctx.textAlign = 'left'; ctx.font = '11px monospace';
  metrics.forEach(function(m, i) { ctx.fillStyle = m.color; ctx.fillText('\u25CF ' + m.label, pad.l + i*140, pad.t - 12); });
  if (history.length < 2) { ctx.fillStyle = colors.text; ctx.textAlign='center'; ctx.fillText('等待数据...', w/2, h/2); return; }
  // 派生 effective_reqs，并按各指标自身最大值归一
  var maxes = {prompt_tps:1, kv_cache_usage:1, effective_reqs:1};
  history.forEach(function(p) {
    p.effective_reqs = (p.running_reqs|0) + (p.waiting_reqs|0);
    metrics.forEach(function(m) { if (p[m.key] > maxes[m.key]) maxes[m.key] = p[m.key]; });
  });
  metrics.forEach(function(m) {
    var max = maxes[m.key];
    ctx.strokeStyle = m.color; ctx.lineWidth = 2; ctx.beginPath();
    history.forEach(function(p, i) {
      var x = pad.l + (history.length === 1 ? cw/2 : (i/(history.length-1))*cw);
      var y = pad.t + ch - (p[m.key]/max)*ch;
      if (i === 0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
    });
    ctx.stroke();
    var last = history[history.length-1];
    var lx = pad.l + cw, ly = pad.t + ch - (last[m.key]/max)*ch;
    ctx.fillStyle = m.color; ctx.beginPath(); ctx.arc(lx, ly, 3, 0, Math.PI*2); ctx.fill();
  });
  ctx.fillStyle = colors.text; ctx.textAlign = 'left'; ctx.font = '9px monospace';
  ctx.fillText(fmtTime(history[0].timestamp), pad.l, h - 8);
  ctx.textAlign = 'right'; ctx.fillText(fmtTime(history[history.length-1].timestamp), pad.l+cw, h - 8);
}

// ---- 主循环 ----
setInterval(loadTasks, REFRESH);
setInterval(loadLatency, REFRESH);
setInterval(loadInstances, REFRESH);
loadTasks(); loadLatency(); loadInstances();
</script>
</body>
</html>
"""


def register_dashboard(app: FastAPI):
    """注册 Dashboard UI 及其 API 路由"""

    @app.get("/ui", response_class=HTMLResponse)
    async def dashboard_page():
        return HTMLResponse(content=DASHBOARD_HTML)

    @app.get("/ui/api/tasks")
    async def api_tasks(request: Request, page: int = 1, page_size: int = 20):
        store = request.app.state.store
        tasks, total = await store.get_tasks_page(page, page_size)
        result = []
        for t in tasks:
            result.append({
                "task_id": t.task_id,
                "user_ip": t.user_ip,
                "identifier_hex": t.identifier_hex,
                "identifier": asdict(t.identifier) if t.identifier else None,
                "prefill_instance_ip": t.prefill_instance_ip,
                "prefill_instance_port": t.prefill_instance_port,
                "decode_pool_ip": t.decode_pool_ip,
                "decode_pool_port": t.decode_pool_port,
                "original_payload": t.original_payload,
                "status": t.status,
            })
        return {"tasks": result, "total": total, "page": page, "page_size": page_size}

    @app.get("/ui/api/decode_pools")
    async def api_decode_pools(request: Request):
        store = request.app.state.store
        pools = await store.get_all_decode_pools()
        result = []
        for p in pools:
            result.append({
                "decode_pool_id": p.decode_pool_id,
                "ip": p.ip,
                "port": p.port,
                "latency": p.latency,
            })
        return {"pools": result}

    @app.get("/ui/api/instances")
    async def api_instances(request: Request):
        store = request.app.state.store
        instances = await store.get_all_instances()
        now = time.time()
        heartbeat_timeout = getattr(request.app.state.config.heartbeat, 'heartbeat_timeout', 120)
        result = []
        for i in instances:
            result.append({
                "instance_id": i.instance_id,
                "ip": i.ip,
                "port": i.port,
                "prompt_tps": i.prompt_tps,
                "gen_tps": i.gen_tps,
                "kv_cache_usage": i.kv_cache_usage,
                "running_reqs": i.running_reqs,
                "waiting_reqs": i.waiting_reqs,
                "last_heartbeat": i.last_heartbeat,
                "alive": (now - i.last_heartbeat) <= heartbeat_timeout,
            })
        return {"instances": result}

    @app.get("/ui/api/instances/{instance_id}/history")
    async def api_instance_history(instance_id: int, request: Request):
        store = request.app.state.store
        history = await store.get_instance_history(instance_id)
        return {"history": history}
