import sys, os, warnings; import numpy as np
warnings.filterwarnings("ignore"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from review import SETS, enrich
from evaluate import prepare
from analyze import max_weight_map

def margin(r):
    e=sorted(r["cand_emb"].values(), reverse=True); return (e[0]-e[1]) if len(e)>1 else 1.0
def top1(r): return max(r["cand_emb"], key=r["cand_emb"].get) if r["cand_emb"] else None

print(f"{'錄音':<12}{'MOSS':>8}" + "".join(f"{'m≥'+str(t):>9}" for t in (0.10,0.15,0.20,0.25)))
tot={t:[] for t in (0.10,0.15,0.20,0.25)}; base=[]
for name,jp,rt,wv in SETS:
    rows,mapping=prepare(name,jp,rt,wv); rows=enrich(rows,jp,mapping)
    n=len(rows)
    def acc(pred):
        mp=max_weight_map([(p,r["truth"],r["dur"]) for p,r in zip(pred,rows) if p],None,None)
        return 100*sum(1 for p,r in zip(pred,rows) if mp.get(p)==r["truth"])/n
    b=acc([r["label"] for r in rows]); base.append(b); line=f"{name:<12}{b:>7.1f}%"
    for t in (0.10,0.15,0.20,0.25):
        pred=[(top1(r) if (r["dis_flag"] or r["conf_flag"]) and r["cand_emb"] and margin(r)>=t else r["label"]) for r in rows]
        a=acc(pred); tot[t].append(a); line+=f"{a:>8.1f}%"
    print(line)
print(f"{'平均':<12}{np.mean(base):>7.1f}%" + "".join(f"{np.mean(tot[t]):>8.1f}%" for t in (0.10,0.15,0.20,0.25)))
print(f"{'  (增益)':<12}{'':>8}" + "".join(f"{np.mean(tot[t])-np.mean(base):>+8.1f}" for t in (0.10,0.15,0.20,0.25)))
