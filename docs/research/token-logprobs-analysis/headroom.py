#!/usr/bin/env python3
"""Is there headroom for a learned combiner (e.g. a small CNN) over these two channels?

Three measurements that bound / motivate any such model:

1. ORACLE CEILING - a perfect per-segment selector between MOSS and the embedding.
   No combiner of these two channels can beat this. If it is close to the current
   MOSS accuracy, the whole direction is not worth building.

2. TEMPORAL STRUCTURE - are errors bursty or i.i.d.? A CNN's only advantage over the
   per-segment rule is seeing neighbours. If errors are i.i.d., local context adds nothing.

3. NEIGHBOUR INFORMATIVENESS - does a neighbour's disagreement predict this segment's
   error, beyond its own disagreement flag? This is exactly what a 2xK kernel could learn.
"""
import sys, os, math, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import prepare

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


def analyse(name, rows):
    n = len(rows)
    moss_ok = sum(1 for r in rows if not r["wrong"])
    emb_ok = sum(1 for r in rows if r["emb_wrong"] is False)
    # 1. oracle: pick whichever is right
    oracle = sum(1 for r in rows if (not r["wrong"]) or (r["emb_wrong"] is False))
    both_bad = sum(1 for r in rows if r["wrong"] and r["emb_wrong"] is not False)
    print(f"\n=== {name} (n={n}) ===")
    print(f"  MOSS {100*moss_ok/n:.1f}%   聲紋 {100*emb_ok/n:.1f}%   "
          f"**ORACLE 上限 {100*oracle/n:.1f}%**   兩者皆錯 {100*both_bad/n:.1f}%")
    print(f"  → 完美選擇器最多能把錯誤率從 {100*(n-moss_ok)/n:.1f}% 降到 {100*both_bad/n:.1f}%"
          f"（可救回 {100*(oracle-moss_ok)/max(1,n-moss_ok):.0f}% 的錯誤）")

    # 2. burstiness of errors
    seq = [1 if r["wrong"] else 0 for r in rows]
    p_err = sum(seq) / n
    trans = sum(1 for a, b in zip(seq, seq[1:]) if a == 1 and b == 1)
    exp_trans = p_err * p_err * (n - 1)
    runs, cur = [], 0
    for s in seq:
        if s: cur += 1
        elif cur: runs.append(cur); cur = 0
    if cur: runs.append(cur)
    print(f"  [時間結構] P(err)={p_err:.3f}  P(err|prev err)="
          f"{trans/max(1,sum(seq[:-1])):.3f}  連續錯誤對={trans}（i.i.d. 預期 {exp_trans:.0f}）")
    print(f"             錯誤 run 數={len(runs)}  平均長度={np.mean(runs):.2f}  最長={max(runs) if runs else 0}")

    # 3. neighbour informativeness
    dis = [1 if r["dis_flag"] else 0 for r in rows]
    for k, lbl in ((1, "±1"), (2, "±2")):
        ctx = []
        for i in range(n):
            lo, hi = max(0, i - k), min(n, i + k + 1)
            ctx.append(sum(dis[lo:hi]) - dis[i])
        grp = {}
        for r, c in zip(rows, ctx):
            grp.setdefault(min(c, 3), []).append(r["wrong"])
        parts = [f"鄰居不一致{c}個→err {100*np.mean(v):.0f}%(n={len(v)})"
                 for c, v in sorted(grp.items())]
        print(f"  [鄰居 {lbl}] " + "  ".join(parts))
    # own-flag-only baseline for comparison
    own = {}
    for r in rows:
        own.setdefault(r["dis_flag"], []).append(r["wrong"])
    print("  [自身] " + "  ".join(
        f"dis={k}→err {100*np.mean(v):.0f}%(n={len(v)})" for k, v in sorted(own.items())))
    return oracle / n, moss_ok / n


if __name__ == "__main__":
    tot = []
    for name, jp, rt, wv in SETS:
        rows, _ = prepare(name, jp, rt, wv)
        tot.append(analyse(name, rows))
    print("\n" + "=" * 70)
    print(f"平均：MOSS {100*np.mean([t[1] for t in tot]):.1f}%  →  "
          f"ORACLE 上限 {100*np.mean([t[0] for t in tot]):.1f}%  "
          f"（最大可得 +{100*np.mean([t[0]-t[1] for t in tot]):.1f} 個百分點）")
