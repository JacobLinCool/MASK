import json, sys, math, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import prepare
from analyze import max_weight_map

def strategies(rows, title):
    def acc(pred, name):
        pairs=[(p,r["truth"],r["dur"]) for p,r in zip(pred,rows) if p]
        mp=max_weight_map(pairs,None,None)
        ok=sum(1 for p,r in zip(pred,rows) if mp.get(p)==r["truth"])
        okd=sum(r["dur"] for p,r in zip(pred,rows) if mp.get(p)==r["truth"])
        td=sum(r["dur"] for r in rows)
        print(f"    {name:<22} segment {100*ok/len(rows):5.1f}%   time-weighted {100*okd/td:5.1f}%")
    print(f"\n=== {title} (n={len(rows)}) ===")
    acc([r["label"] for r in rows], "moss_only")
    acc([r["emb"] or r["label"] for r in rows], "emb_only")
    acc([(r["label"] if r["p"]>=0.9 or not r["emb"] else r["emb"]) for r in rows], "低信心改用聲紋")

if __name__=="__main__":
    args=sys.argv[1:]; allr=[]
    for i in range(0,len(args),4):
        lab,jp,rt,wv=args[i:i+4]
        rows,_=prepare(lab,jp,rt,wv); allr+=rows; strategies(rows,lab)
    if len(args)>4: strategies(allr,"POOLED")
