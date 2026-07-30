#!/usr/bin/env python3
"""Human-in-the-loop: how few decisions get us to a correct labelling?

Two things decide that:
  A. RANKING - if the human reviews the top-K flagged segments, how much of the
     error is gone? (effort curve; oracle = errors first)
  B. CANDIDATES - when we flag a segment, can we present a SHORT ranked list that
     contains the truth? Top-2 containing the truth turns a 7-way pick into a
     yes/no, which is what actually makes review fast.

Candidate sources, both permutation-safe (scored per label, not per raw id):
  moss  - digit distribution at the speaker-label position
  emb   - cosine from the segment embedding to each label centroid
  fused - rank fusion of the two
"""
import sys, os, math, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import prepare, CONF, FIT
from analyze import max_weight_map
import json

B = "/Users/jacoblincool/Documents/GitHub/MILK Transcribe/experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio"
SETS = [
    ("zh s01s02", "aishell_r002_s01s02.json",
     f"{B}/aishell4_r002_holdouts/rttm/aishell4-20200708-r002-s01-s02-first-hour.rttm",
     f"{B}/aishell4_r002_holdouts/audio/aishell4-20200708-r002-s01-s02-first-hour.wav"),
    ("zh s03s04", "aishell_r002_s03s04.json",
     f"{B}/aishell4_r002_holdouts/rttm/aishell4-20200708-r002-s03-s04-first-hour.rttm",
     f"{B}/aishell4_r002_holdouts/audio/aishell4-20200708-r002-s03-s04-first-hour.wav"),
    ("en Bro003", "icsi_Bro003.json",
     f"{B}/icsi_sdm_evaluation_assets/rttm/Bro003_first_hour.rttm",
     f"{B}/icsi_sdm_evaluation_assets/audio/Bro003_first_hour_sdm6.wav"),
    ("en Bro004", "icsi_Bro004.json",
     f"{B}/icsi_sdm_evaluation_assets/rttm/Bro004_first_hour.rttm",
     f"{B}/icsi_sdm_evaluation_assets/audio/Bro004_first_hour_sdm6.wav"),
]
DIGITS = {15 + i: str(i) for i in range(10)}


def enrich(rows, jpath, mapping):
    """Attach per-label candidate scores from both channels."""
    labels = sorted(mapping.keys())
    vecs = np.load(jpath.replace(".json", ".emb.npz"))["v"]
    # rebuild centroids exactly as evaluate.prepare did
    acc = {}
    for r, v in zip(rows, vecs):
        if not np.all(v == 0) and r["p"] >= CONF and r["dur"] >= FIT:
            acc.setdefault(r["label"], []).append(v)
    cents = {k: np.mean(v, 0) / (np.linalg.norm(np.mean(v, 0)) + 1e-9) for k, v in acc.items()}
    for r, v in zip(rows, vecs):
        # MOSS candidate scores: digit distribution -> label
        moss = {}
        for d, lp in r["digit_logprobs"].items():
            lab = "S0" + d if len("S0" + d) == len(r["label"]) else "S" + d.rjust(2, "0")
            if lab in mapping:
                moss[lab] = lp
        r["cand_moss"] = moss
        emb = {}
        if not np.all(v == 0):
            for lab, c in cents.items():
                emb[lab] = float(np.dot(v, c))
        r["cand_emb"] = emb
        # fused: rank-sum (lower is better), only labels seen by both
        ranks = {}
        for src in (moss, emb):
            for i, (lab, _) in enumerate(sorted(src.items(), key=lambda kv: -kv[1])):
                ranks[lab] = ranks.get(lab, 0) + i
        r["cand_fused"] = {k: -v for k, v in ranks.items()}
        r["truth_label"] = next((l for l, t in mapping.items() if t == r["truth"]), None)
    return rows


def topk_hit(rows, key, k):
    hit = tot = 0
    for r in rows:
        if not r["truth_label"] or not r[key]:
            continue
        tot += 1
        top = [l for l, _ in sorted(r[key].items(), key=lambda kv: -kv[1])[:k]]
        hit += r["truth_label"] in top
    return hit / tot if tot else 0.0, tot


def effort_curve(rows, score, name, budgets):
    """Human reviews top-K by `score` (desc). Report accuracy after fixing them."""
    n = len(rows)
    err = sum(1 for r in rows if r["wrong"])
    order = sorted(range(n), key=lambda i: -score(rows[i]))
    out = []
    for k in budgets:
        fixed = sum(1 for i in order[:k] if rows[i]["wrong"])
        out.append(100 * (n - err + fixed) / n)
    print(f"    {name:<20} " + "  ".join(f"{v:5.1f}%" for v in out))


def run(name, jp, rt, wv):
    rows, mapping = prepare(name, jp, rt, wv)
    rows = enrich(rows, jp, mapping)
    n = len(rows)
    err = sum(1 for r in rows if r["wrong"])
    n_spk = len(mapping)
    print(f"\n=== {name} (n={n}, {n_spk} 位語者, 錯誤 {err} = {100*err/n:.1f}%) ===")

    budgets = [int(n * f) for f in (0.05, 0.10, 0.20, 0.30, 0.50)]
    print(f"  [投入-回報] 複查前 {['%d(%d%%)' % (b, 100*b/n) for b in budgets]}")
    print(f"    {'策略':<20} " + "  ".join(f"{100*b/n:4.0f}%" for b in budgets))
    effort_curve(rows, lambda r: 1.0 if r["wrong"] else 0.0, "oracle(上限)", budgets)
    effort_curve(rows, lambda r: (2.0 if r["dis_flag"] else 0.0) + (1.0 - r["p"]), "不一致+信心", budgets)
    effort_curve(rows, lambda r: 1.0 if r["dis_flag"] else 0.0, "只用不一致", budgets)
    effort_curve(rows, lambda r: 1.0 - r["p"], "只用信心", budgets)
    effort_curve(rows, lambda r: r["dur"], "只看長片段", budgets)
    rng = np.random.default_rng(0)
    effort_curve(rows, lambda r: rng.random(), "隨機", budgets)

    print("  [候選品質] 真值落在前 k 名的比例：")
    for key, lbl in (("cand_moss", "MOSS 分布"), ("cand_emb", "聲紋距離"), ("cand_fused", "兩者融合")):
        vals = [f"top{k}={100*topk_hit(rows, key, k)[0]:5.1f}%" for k in (1, 2, 3)]
        print(f"    {lbl:<12} " + "  ".join(vals))
    flagged = [r for r in rows if r["dis_flag"] or r["conf_flag"]]
    if flagged:
        print(f"  [被標記的 {len(flagged)} 段] 真值落在前 k 名：")
        for key, lbl in (("cand_moss", "MOSS 分布"), ("cand_emb", "聲紋距離"), ("cand_fused", "兩者融合")):
            vals = [f"top{k}={100*topk_hit(flagged, key, k)[0]:5.1f}%" for k in (1, 2, 3)]
            print(f"    {lbl:<12} " + "  ".join(vals))
    return rows


if __name__ == "__main__":
    for s in SETS:
        run(*s)
