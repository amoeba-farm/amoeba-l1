"""summ.py RUN...: one JSON line per measure.sh run (in runs/): rates, socket and quorum latency, the leader's
execution job, and each validator's worm counters and view check (tensor/release/docs/worm.md)."""
import json,sys,glob
rows=[]
for n in sys.argv[1:]:
    try: d=json.load(open(f"runs/{n}/release-audit.json")); s=json.load(open(f"runs/{n}/summary.json"))
    except Exception as e: rows.append(dict(run=n,error=str(e))); continue
    st=s["live_execution"]["stages"]["0"]
    worms={}
    for r in range(4):
        try: j=json.load(open(f"runs/{n}/result-{r}.json"))
        except Exception: continue
        def find(x):
            if isinstance(x,dict):
                if isinstance(x.get("worm"),dict) and "launched" in x["worm"]: return x["worm"]
                for v in x.values():
                    q=find(v)
                    if q: return q
            if isinstance(x,list):
                for v in x:
                    q=find(v)
                    if q: return q
        w=find(j)
        if w: worms[r]=dict(launched=w["launched"],evals_per_s=w["evals_per_s"],eval_ms=w["eval_ms_mean"],eval_ms_max=w["eval_ms_max"],
                             fresh=w["slot0"]["fresh"],invalid=w["slot0"]["invalid"],view_equal=w.get("view_vs_book",{}).get("equal"),S=w["S"],slots=w.get("slots"))
    rows.append(dict(run=n,committed=round(d["committed_per_second"]),p50=round(d["socket_p50_ms"],1),p99=round(d["socket_p99_ms"],1),
        exec_p50=st["canonical_execution"]["p50_ms"],exec_p99=st["canonical_execution"]["p99_ms"],
        quorum={k:[v["p50_ms"],v["p99_ms"]] for k,v in s["latency"].items()},
        admitted=d["admitted_requests"],edge_denied=d["edge_denials_received"],refused=d["refused_funded_replies"],worm=worms))
for r in rows: print(json.dumps(r))
