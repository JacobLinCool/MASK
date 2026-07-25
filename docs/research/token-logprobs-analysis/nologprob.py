import sys, os, json, warnings; import numpy as np
warnings.filterwarnings("ignore"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from review import SETS
from evaluate import prepare, CONF, FIT
from analyze import max_weight_map

def centroids(rows, vecs, use_conf):
    acc={}
    for r,v in zip(rows,vecs):
        if np.all(v==0) or r["dur"]<FIT: continue
        if use_conf and r["p"]<CONF: continue
        acc.setdefault(r["label"],[]).append(v)
    return {k: np.mean(v,0)/(np.linalg.norm(np.mean(v,0))+1e-9) for k,v in acc.items()}

print("【A. 質心擬合是否需要 logprob 信心條件】")
print(f"{'錄音':<12}{'MOSS':>8}{'質心用信心+長度':>16}{'質心只用長度':>14}")
resA={"conf":[],"nolp":[]}; base=[]
resB={k:[] for k in ("dis+conf","dis+short","dis only","short only")}
for name,jp,rt,wv in SETS:
    rows,mapping=prepare(name,jp,rt,wv); n=len(rows)
    vecs=np.load(jp.replace(".json",".emb.npz"))["v"]
    def acc(pred):
        mp=max_weight_map([(p,r["truth"],r["dur"]) for p,r in zip(pred,rows) if p],None,None)
        return 100*sum(1 for p,r in zip(pred,rows) if mp.get(p)==r["truth"])/n
    b=acc([r["label"] for r in rows]); base.append(b); line=f"{name:<12}{b:>7.1f}%"
    for key,uc in (("conf",True),("nolp",False)):
        C=centroids(rows,vecs,uc); pred=[]
        for r,v in zip(rows,vecs):
            if np.all(v==0) or not C: pred.append(r["label"]); continue
            sc=sorted(((float(np.dot(v,c)),k) for k,c in C.items()), reverse=True)
            k1,m = sc[0][1], (sc[0][0]-sc[1][0]) if len(sc)>1 else 1.0
            dis = k1!=r["label"]
            flag = dis or (r["dur"]<1.0)          # logprob-free flag
            pred.append(k1 if (flag and m>=0.10) else r["label"])
        a=acc(pred); resA[key].append(a); line+=f"{a:>15.1f}%"
    print(line)
print(f"{'平均':<12}{np.mean(base):>7.1f}%{np.mean(resA['conf']):>15.1f}%{np.mean(resA['nolp']):>13.1f}%")

print("\n【B. 複查排序：有無 logprob 的差異】(複查 20% 後準確率)")
print(f"{'錄音':<12}{'不一致+信心':>12}{'不一致+短優先':>14}{'只用不一致':>12}{'只用短':>10}")
for name,jp,rt,wv in SETS:
    rows,mapping=prepare(name,jp,rt,wv); n=len(rows); err=sum(1 for r in rows if r["wrong"])
    vecs=np.load(jp.replace(".json",".emb.npz"))["v"]
    C=centroids(rows,vecs,False)
    for r,v in zip(rows,vecs):
        if np.all(v==0) or not C: r["_dis"]=False; continue
        sc=sorted(((float(np.dot(v,c)),k) for k,c in C.items()), reverse=True)
        r["_dis"]= sc[0][1]!=r["label"]
    k=int(n*0.20)
    def curve(score):
        o=sorted(range(n), key=lambda i: -score(rows[i]))
        return 100*(n-err+sum(1 for i in o[:k] if rows[i]["wrong"]))/n
    v=[curve(lambda r: 2*r["_dis"]+(1-r["p"])),
       curve(lambda r: 2*r["_dis"]+min(1.0,1.0/max(r["dur"],0.1))),
       curve(lambda r: 1.0*r["_dis"]),
       curve(lambda r: 1.0/max(r["dur"],0.1))]
    for kk,x in zip(resB,v): resB[kk].append(x)
    print(f"{name:<12}" + "".join(f"{x:>12.1f}%" for x in v))
print(f"{'平均':<12}" + "".join(f"{np.mean(resB[k]):>12.1f}%" for k in resB))
