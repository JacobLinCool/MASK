#!/usr/bin/env python3
"""Final comparison of error DETECTORS (not correctors), pooled over both recordings.

  conf        - MOSS's own speaker-label confidence p < 0.9
  disagree    - MOSS's label != nearest embedding centroid
  union       - either of the above
  both        - both at once
"""
import json, sys, math, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import load_rttm, dominant_speaker, parse_labels, max_weight_map

BASE = "/Users/jacoblincool/Documents/GitHub/MILK Transcribe/experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/aishell4_r002_holdouts"
SC = os.path.dirname(os.path.abspath(__file__))
CONF, FIT = 0.9, 1.5


def rows_for(stem, rid):
    data = json.load(open(f"{SC}/{stem}.json"))
    turns = load_rttm(f"{BASE}/rttm/{rid}.rttm")
    labels = parse_labels(data["token_logprobs"])
    rows = []
    for seg, lab in zip(data["segments"], labels):
        t, _ = dominant_speaker(turns, seg["start"], seg["end"])
        if t is None:
            continue
        rows.append({**lab, "start": seg["start"], "end": seg["end"],
                     "dur": max(0.0, seg["end"] - seg["start"]),
                     "truth": t, "p": math.exp(lab["logprob"])})
    raw = np.load(f"{SC}/{stem}.emb.npz")["v"]
    vecs = [None if np.all(v == 0) else v for v in raw]
    acc = {}
    for r, v in zip(rows, vecs):
        if v is not None and r["p"] >= CONF and r["dur"] >= FIT:
            acc.setdefault(r["label"], []).append(v)
    cents = {k: np.mean(v, 0) / (np.linalg.norm(np.mean(v, 0)) + 1e-9) for k, v in acc.items()}
    mapping = max_weight_map([(r["label"], r["truth"], r["dur"]) for r in rows], None, None)
    out = []
    for r, v in zip(rows, vecs):
        if v is None or not cents:
            continue
        emb = max(cents, key=lambda k: float(np.dot(v, cents[k])))
        out.append({**r, "emb": emb,
                    "wrong": mapping.get(r["label"]) != r["truth"],
                    "conf_flag": r["p"] < CONF,
                    "dis_flag": emb != r["label"]})
    return out


def prf(rows, flag, name):
    TP = sum(1 for r in rows if flag(r) and r["wrong"])
    FP = sum(1 for r in rows if flag(r) and not r["wrong"])
    FN = sum(1 for r in rows if not flag(r) and r["wrong"])
    n, err = len(rows), sum(1 for r in rows if r["wrong"])
    cov = (TP + FP) / n
    p = TP / (TP + FP) if TP + FP else 0
    rc = TP / (TP + FN) if TP + FN else 0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0
    print(f"  {name:<26} 涵蓋{100*cov:5.1f}%  P={p:.3f}  R={rc:.3f}  F1={f1:.3f}  lift={p/(err/n):.2f}x")


if __name__ == "__main__":
    allr = []
    for s, r in [("aishell_r002_s01s02", "aishell4-20200708-r002-s01-s02-first-hour"),
                 ("aishell_r002_s03s04", "aishell4-20200708-r002-s03-s04-first-hour")]:
        rows = rows_for(s, r)
        allr += rows
        print(f"\n=== {r} (n={len(rows)}, 錯誤率 {100*sum(x['wrong'] for x in rows)/len(rows):.1f}%) ===")
        prf(rows, lambda x: x["conf_flag"], "信心 p<0.9")
        prf(rows, lambda x: x["dis_flag"], "MOSS≠聲紋")
        prf(rows, lambda x: x["conf_flag"] or x["dis_flag"], "union（任一）")
        prf(rows, lambda x: x["conf_flag"] and x["dis_flag"], "both（同時）")
    print(f"\n{'='*72}\n=== POOLED (n={len(allr)}, 錯誤率 "
          f"{100*sum(x['wrong'] for x in allr)/len(allr):.1f}%) ===")
    prf(allr, lambda x: x["conf_flag"], "信心 p<0.9")
    prf(allr, lambda x: x["dis_flag"], "MOSS≠聲紋")
    prf(allr, lambda x: x["conf_flag"] or x["dis_flag"], "union（任一）")
    prf(allr, lambda x: x["conf_flag"] and x["dis_flag"], "both（同時）")
    # 兩訊號的獨立性
    a = sum(1 for r in allr if r["conf_flag"])
    b = sum(1 for r in allr if r["dis_flag"])
    ab = sum(1 for r in allr if r["conf_flag"] and r["dis_flag"])
    print(f"\n  獨立性：信心標記 {a} 段、不一致 {b} 段、重疊僅 {ab} 段"
          f"（若獨立預期 {a*b/len(allr):.0f} 段）")
