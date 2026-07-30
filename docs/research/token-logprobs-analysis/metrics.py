#!/usr/bin/env python3
"""Exact confusion matrix / P / R / F1 for the p<0.9 flag as an error detector."""
import json, sys, math, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import load_rttm, dominant_speaker, parse_labels, max_weight_map

BASE = "/Users/jacoblincool/Documents/GitHub/MILK Transcribe/experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/aishell4_r002_holdouts"
SC = "/private/tmp/claude-501/-Users-jacoblincool-Documents-GitHub-MILK Transcribe/8f5e0be7-e2b0-41a0-8b85-f8d86a3fe0b2/scratchpad/logits"
RECS = [("aishell_r002_s01s02", "aishell4-20200708-r002-s01-s02-first-hour"),
        ("aishell_r002_s03s04", "aishell4-20200708-r002-s03-s04-first-hour")]


def rows_for(stem, rid):
    data = json.load(open(f"{SC}/{stem}.json"))
    turns = load_rttm(f"{BASE}/rttm/{rid}.rttm")
    labels = parse_labels(data["token_logprobs"])
    rows = []
    for seg, lab in zip(data["segments"], labels):
        truth, _ = dominant_speaker(turns, seg["start"], seg["end"])
        if truth is None:
            continue
        rows.append({**lab, "start": seg["start"], "end": seg["end"],
                     "dur": max(0.0, seg["end"] - seg["start"]), "truth": truth})
    mapping = max_weight_map([(r["label"], r["truth"], r["dur"]) for r in rows], None, None)
    for r in rows:
        r["correct"] = mapping.get(r["label"]) == r["truth"]
        r["p"] = math.exp(r["logprob"])
        r["flag"] = r["p"] < 0.9          # positive = "predicted error"
    return rows, mapping


def report(rows, name):
    TP = sum(1 for r in rows if r["flag"] and not r["correct"])
    FP = sum(1 for r in rows if r["flag"] and r["correct"])
    FN = sum(1 for r in rows if not r["flag"] and not r["correct"])
    TN = sum(1 for r in rows if not r["flag"] and r["correct"])
    n, err = len(rows), TP + FN
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    base = err / n
    print(f"\n=== {name} ===")
    print(f"segments={n}  真實錯誤={err} ({100*base:.1f}%)   標記(p<0.9)={TP+FP} ({100*(TP+FP)/n:.1f}%)")
    print(f"                預測錯誤   預測正確")
    print(f"  實際錯誤   TP={TP:<8} FN={FN}")
    print(f"  實際正確   FP={FP:<8} TN={TN}")
    print(f"  precision={prec:.3f}  recall={rec:.3f}  F1={f1:.3f}")
    print(f"  specificity={TN/(TN+FP):.3f}   lift={prec/base:.2f}x   base_rate={base:.3f}")
    # 反向：p>=0.9 當作「預測正確」的品質
    npv = TN / (TN + FN) if TN + FN else 0.0
    print(f"  [p>=0.9 當『可信』] 該群正確率(NPV)={npv:.3f}  涵蓋 {100*(TN+FN)/n:.1f}% 段落")
    return TP, FP, FN, TN


if __name__ == "__main__":
    tot = [0, 0, 0, 0]
    allrows = []
    for stem, rid in RECS:
        rows, _ = rows_for(stem, rid)
        allrows += rows
        for i, v in enumerate(report(rows, stem)):
            tot[i] += v
    print("\n" + "=" * 46)
    report(allrows, "POOLED（兩段合併）")
