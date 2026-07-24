#!/usr/bin/env python3
"""Corpus-agnostic evaluation: confidence vs embedding-disagreement as error detectors.

usage: evaluate.py <label> <moss.json> <rttm> <wav> [<label> <json> <rttm> <wav> ...]

Reports, per recording and pooled:
  - MOSS attribution accuracy (segment and time-weighted)
  - p<0.9 confidence flag as an error detector (P/R/F1)
  - MOSS != nearest-embedding-centroid as an error detector (P/R/F1)
  - the union, and whether the two signals overlap more than chance
  - who is right at disagreements (can either signal CORRECT, not just detect?)
"""
import json, sys, math, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import load_rttm, dominant_speaker, parse_labels, max_weight_map

CONF, FIT = 0.9, 1.5


def embeddings(rows, wav, cache):
    if os.path.exists(cache):
        raw = np.load(cache)["v"]
        return [None if np.all(v == 0) else v for v in raw]
    from pyannote.audio import Inference, Model
    from pyannote.core import Segment
    inf = Inference(Model.from_pretrained(
        "pyannote/wespeaker-voxceleb-resnet34-LM"), window="whole")
    out = []
    for i, r in enumerate(rows):
        if r["dur"] < 0.35:
            out.append(None); continue
        try:
            v = np.asarray(inf.crop(wav, Segment(r["start"], r["end"]))).reshape(-1)
            out.append(v / (np.linalg.norm(v) + 1e-9))
        except Exception:
            out.append(None)
        if (i + 1) % 200 == 0:
            print(f"      embedded {i+1}/{len(rows)}", flush=True)
    dim = next((len(v) for v in out if v is not None), 256)
    np.savez(cache, v=np.array([np.zeros(dim) if v is None else v for v in out]))
    return out


def prepare(label, jpath, rttm, wav):
    data = json.load(open(jpath))
    turns = load_rttm(rttm)
    labels = parse_labels(data["token_logprobs"])
    rows = []
    for seg, lab in zip(data["segments"], labels):
        t, _ = dominant_speaker(turns, seg["start"], seg["end"])
        if t is None:
            continue
        rows.append({**lab, "start": seg["start"], "end": seg["end"],
                     "dur": max(0.0, seg["end"] - seg["start"]),
                     "truth": t, "p": math.exp(lab["logprob"])})
    vecs = embeddings(rows, wav, jpath.replace(".json", ".emb.npz"))
    acc = {}
    for r, v in zip(rows, vecs):
        if v is not None and r["p"] >= CONF and r["dur"] >= FIT:
            acc.setdefault(r["label"], []).append(v)
    cents = {k: np.mean(v, 0) / (np.linalg.norm(np.mean(v, 0)) + 1e-9)
             for k, v in acc.items()}
    mapping = max_weight_map([(r["label"], r["truth"], r["dur"]) for r in rows], None, None)
    out = []
    for r, v in zip(rows, vecs):
        emb = (max(cents, key=lambda k: float(np.dot(v, cents[k])))
               if v is not None and cents else None)
        out.append({**r, "emb": emb,
                    "wrong": mapping.get(r["label"]) != r["truth"],
                    "emb_wrong": (mapping.get(emb) != r["truth"]) if emb else None,
                    "conf_flag": r["p"] < CONF,
                    "dis_flag": emb is not None and emb != r["label"]})
    return out, mapping


def prf(rows, flag, name):
    TP = sum(1 for r in rows if flag(r) and r["wrong"])
    FP = sum(1 for r in rows if flag(r) and not r["wrong"])
    FN = sum(1 for r in rows if not flag(r) and r["wrong"])
    n, err = len(rows), sum(1 for r in rows if r["wrong"])
    p = TP / (TP + FP) if TP + FP else 0
    rc = TP / (TP + FN) if TP + FN else 0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0
    print(f"    {name:<22} 涵蓋{100*(TP+FP)/n:5.1f}%  P={p:.3f} R={rc:.3f} "
          f"F1={f1:.3f} lift={p/(err/n) if err else 0:.2f}x")


def report(rows, title):
    n = len(rows)
    err = sum(1 for r in rows if r["wrong"])
    okd = sum(r["dur"] for r in rows if not r["wrong"])
    totd = sum(r["dur"] for r in rows)
    print(f"\n=== {title} (n={n}) ===")
    print(f"    MOSS accuracy: segment {100*(n-err)/n:.1f}%  time-weighted {100*okd/totd:.1f}%"
          f"   (錯誤率 {100*err/n:.1f}%)")
    prf(rows, lambda r: r["conf_flag"], "信心 p<0.9")
    prf(rows, lambda r: r["dis_flag"], "MOSS≠聲紋")
    prf(rows, lambda r: r["conf_flag"] or r["dis_flag"], "union")
    dis = [r for r in rows if r["dis_flag"]]
    if dis:
        m_ok = sum(1 for r in dis if not r["wrong"])
        e_ok = sum(1 for r in dis if r["emb_wrong"] is False)
        print(f"    不一致 n={len(dis)}：MOSS 對 {100*m_ok/len(dis):.0f}% / "
              f"聲紋對 {100*e_ok/len(dis):.0f}% / 都錯 {100*(len(dis)-m_ok-e_ok)/len(dis):.0f}%")
    lo = [r for r in rows if r["conf_flag"] and r["emb"] is not None]
    if lo:
        m_ok = sum(1 for r in lo if not r["wrong"])
        e_ok = sum(1 for r in lo if r["emb_wrong"] is False)
        print(f"    低信心 n={len(lo)}：MOSS 對 {m_ok} / 聲紋對 {e_ok}")
    a = sum(1 for r in rows if r["conf_flag"])
    b = sum(1 for r in rows if r["dis_flag"])
    ab = sum(1 for r in rows if r["conf_flag"] and r["dis_flag"])
    if a and b:
        print(f"    獨立性：信心 {a}／不一致 {b}／重疊 {ab}（隨機預期 {a*b/n:.0f}）")
    # embedding-only accuracy for reference
    emb_ok = sum(1 for r in rows if r["emb_wrong"] is False)
    emb_n = sum(1 for r in rows if r["emb_wrong"] is not None)
    if emb_n:
        print(f"    參考：聲紋單獨 accuracy {100*emb_ok/emb_n:.1f}%")


if __name__ == "__main__":
    args = sys.argv[1:]
    allr = []
    for i in range(0, len(args), 4):
        label, jp, rt, wv = args[i:i+4]
        rows, _ = prepare(label, jp, rt, wv)
        allr += rows
        report(rows, label)
    if len(args) > 4:
        print("\n" + "=" * 72)
        report(allr, "POOLED")
