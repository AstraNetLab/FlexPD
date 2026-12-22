import json
import glob
for g in ["A0", "A1", "A2", "A3", "A4"]:
    pat = ("simulator_v5/artifacts/logs/s19_scale_s777/logs/run_seed*.jsonl" if g == "A0"
           else f"simulator_v5/artifacts/logs/abl_{g}_s777/logs/run_seed*.jsonl")
    fs = glob.glob(pat)
    if not fs:
        print(g, "MISSING")
        continue
    rows = [json.loads(l) for l in open(fs[0]) if l.strip()]
    eps = sorted({r["ep"] for r in rows})
    tail = [r for r in rows if r["ep"] >= eps[-60]]
    rd = lambda r: float(r.get("r_done") or 0.0)
    nd = lambda r: int(r.get("n_done") or 0)
    num = sum(rd(r) * nd(r) for r in tail)
    den = sum(nd(r) for r in tail)
    # 按世界分别统计
    per = {}
    for r in tail:
        k = r.get("world") or r.get("tag") or "?"
        per.setdefault(k, [0.0, 0])
        per[k][0] += rd(r) * nd(r)
        per[k][1] += nd(r)
    s = " ".join(f"{k}={v[0]/v[1]:+.3f}" for k, v in sorted(per.items()) if v[1])
    print(f"{g}: overall={num/den:+.4f} eps={len(eps)} | {s}")
