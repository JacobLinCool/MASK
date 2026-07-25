import sys, os, warnings; import numpy as np
warnings.filterwarnings("ignore"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from review import SETS, enrich
from evaluate import prepare

def margin(r):
    e=sorted(r["cand_emb"].values(), reverse=True)
    return (e[0]-e[1]) if len(e)>1 else 1.0

def top1(r): 
    return max(r["cand_emb"], key=r["cand_emb"].get) if r["cand_emb"] else None

allf=[]
for name,jp,rt,wv in SETS:
    rows,mapping=prepare(name,jp,rt,wv); rows=enrich(rows,jp,mapping)
    allf += [r for r in rows if (r["dis_flag"] or r["conf_flag"]) and r["cand_emb"] and r["truth_label"]]
print(f"被標記且可評分的片段合計 n={len(allf)}\n")
print(f"{'聲紋 margin 區間':<18}{'n':>6}{'top1 命中':>10}{'top2 命中':>10}{'top3 命中':>10}")
bands=[(0.25,9),(0.15,0.25),(0.08,0.15),(0.04,0.08),(0,0.04)]
for lo,hi in bands:
    g=[r for r in allf if lo<=margin(r)<hi]
    if not g: continue
    def hit(k):
        return 100*np.mean([r["truth_label"] in [l for l,_ in sorted(r["cand_emb"].items(),key=lambda kv:-kv[1])[:k]] for r in g])
    lab=f"≥{lo}" if hi==9 else f"{lo}–{hi}"
    print(f"{lab:<18}{len(g):>6}{hit(1):>9.0f}%{hit(2):>9.0f}%{hit(3):>9.0f}%")
print()
# MOSS 與聲紋 top1 是否一致，也是一種可信度
agree=[r for r in allf if top1(r)==r["label"]]; dis=[r for r in allf if top1(r)!=r["label"]]
for g,lab in ((agree,"聲紋 top1 == MOSS"),(dis,"聲紋 top1 != MOSS")):
    if not g: continue
    m=100*np.mean([r["truth_label"]==r["label"] for r in g]); e=100*np.mean([r["truth_label"]==top1(r) for r in g])
    print(f"  {lab}（n={len(g)}）：MOSS 對 {m:.0f}%   聲紋 top1 對 {e:.0f}%")
