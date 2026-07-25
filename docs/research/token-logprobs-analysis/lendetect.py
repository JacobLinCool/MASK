import sys, os, re, json, warnings; import numpy as np
warnings.filterwarnings("ignore"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from review import SETS, enrich
from evaluate import prepare
from length import is_filler, clean

allr=[]
for name,jp,rt,wv in SETS:
    rows,mapping=prepare(name,jp,rt,wv); rows=enrich(rows,jp,mapping)
    by={round(s["start"],2):s.get("text","") for s in json.load(open(jp))["segments"]}
    for r in rows: r["text"]=by.get(round(r["start"],2),"")
    allr+=rows
n=len(allr); err=sum(1 for r in allr if r["wrong"]); td=sum(r["dur"] for r in allr)
print(f"n={n}  錯誤 {err} ({100*err/n:.1f}%)  總時長 {td/60:.0f} 分鐘\n")
def prf(flag,name):
    TP=sum(1 for r in allr if flag(r) and r["wrong"]); FP=sum(1 for r in allr if flag(r) and not r["wrong"])
    FN=sum(1 for r in allr if not flag(r) and r["wrong"])
    p=TP/(TP+FP) if TP+FP else 0; rc=TP/(TP+FN) if TP+FN else 0
    f1=2*p*rc/(p+rc) if p+rc else 0
    fd=sum(r["dur"] for r in allr if flag(r))
    print(f"  {name:<28}涵蓋 {100*(TP+FP)/n:4.1f}% 段 / {100*fd/td:4.1f}% 時長   P={p:.3f} R={rc:.3f} F1={f1:.3f}")
print("【單一訊號】")
prf(lambda r: r["dur"]<1.0, "長度 <1s")
prf(lambda r: r["dur"]<2.0, "長度 <2s")
prf(lambda r: is_filler(r["text"]), "filler/backchannel")
prf(lambda r: r["dis_flag"], "MOSS≠聲紋")
prf(lambda r: r["conf_flag"], "信心 p<0.9")
print("【組合】")
prf(lambda r: r["dur"]<1.0 or r["dis_flag"], "長度<1s 或 不一致")
prf(lambda r: r["dur"]<2.0 and r["dis_flag"], "長度<2s 且 不一致")
prf(lambda r: r["dur"]<1.0 or is_filler(r["text"]), "長度<1s 或 filler")
prf(lambda r: (r["dur"]<1.0 or r["dis_flag"] or r["conf_flag"]), "三者任一")
print("\n【時間加權視角：完全自動時的品質】")
ok_d=sum(r["dur"] for r in allr if not r["wrong"])
print(f"  segment 準確率 {100*(n-err)/n:.1f}%   但 time-weighted 準確率 {100*ok_d/td:.1f}%")
for t in (1.0,2.0,5.0):
    g=[r for r in allr if r["dur"]>=t]
    print(f"  只看 ≥{t}s 的片段（{100*sum(x['dur'] for x in g)/td:.0f}% 時長）：準確率 {100*np.mean([not r['wrong'] for r in g]):.1f}%")
