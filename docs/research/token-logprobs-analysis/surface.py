#!/usr/bin/env python3
"""Accuracy surface over (MOSS confidence >= X) x (duration >= Y).

Answers: which segments can be trusted outright, and what do we keep if we demand
a given purity? Reports accuracy, segment coverage, and speech-time coverage.
"""
import sys, os, math, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from review import SETS
from evaluate import prepare

P_THR = [0.0, 0.5, 0.9, 0.99, 0.999, 0.99999]
D_THR = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]


def main():
    allr = []
    for name, jp, rt, wv in SETS:
        rows, _ = prepare(name, jp, rt, wv)
        allr += rows
    n = len(allr)
    td = sum(r["dur"] for r in allr)
    print(f"n={n}  總時長 {td/60:.0f} 分鐘  整體準確率 "
          f"{100*np.mean([not r['wrong'] for r in allr]):.1f}%\n")

    # p 的分布（確認飽和程度）
    ps = np.array([r["p"] for r in allr])
    print("MOSS 語者信心 p 的分布：")
    for lo, hi in [(0, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 0.999), (0.999, 1.01)]:
        c = int(((ps >= lo) & (ps < hi)).sum())
        print(f"  {lo:<7}≤ p <{hi:<8} n={c:>5} ({100*c/n:4.1f}%)")
    print()

    for metric, title in (("acc", "【正確率 %】"), ("seg", "【涵蓋段數 %】"), ("time", "【涵蓋時長 %】")):
        print(title)
        head = "  p≥\\d≥ " + "".join(f"{d:>8.1f}s" for d in D_THR)
        print(head)
        for X in P_THR:
            line = f"  {X:<7}"
            for Y in D_THR:
                g = [r for r in allr if r["p"] >= X and r["dur"] >= Y]
                if not g:
                    line += f"{'-':>9}"
                    continue
                if metric == "acc":
                    v = 100 * np.mean([not r["wrong"] for r in g])
                elif metric == "seg":
                    v = 100 * len(g) / n
                else:
                    v = 100 * sum(r["dur"] for r in g) / td
                line += f"{v:>8.1f}%"
            print(line)
        print()

    # 達到指定純度時，最多能保留多少
    print("【給定目標純度，最佳操作點（以保留時長最大化）】")
    for target in (0.90, 0.95, 0.98, 0.99):
        best = None
        for X in P_THR:
            for Y in np.arange(0, 20.1, 0.25):
                g = [r for r in allr if r["p"] >= X and r["dur"] >= Y]
                if len(g) < 30:
                    continue
                acc = np.mean([not r["wrong"] for r in g])
                if acc >= target:
                    cov_t = sum(r["dur"] for r in g) / td
                    if best is None or cov_t > best[2]:
                        best = (X, Y, cov_t, len(g) / n, acc)
        if best:
            X, Y, ct, cs, acc = best
            print(f"  純度≥{100*target:.0f}%：p≥{X:<8} 且 長度≥{Y:>5.2f}s  →  "
                  f"實際準確率 {100*acc:.1f}%，保留 {100*cs:.1f}% 段 / {100*ct:.1f}% 時長")
        else:
            print(f"  純度≥{100*target:.0f}%：無法達成")

    # 長度單獨 vs 加上信心，看信心的邊際貢獻
    print("\n【信心的邊際貢獻（固定長度門檻，比較 p 無條件 vs p≥0.9）】")
    print(f"  {'長度≥':<8}{'全部 acc':>10}{'n':>7}{'p≥0.9 acc':>12}{'n':>7}{'增益':>8}")
    for Y in D_THR:
        a = [r for r in allr if r["dur"] >= Y]
        b = [r for r in a if r["p"] >= 0.9]
        if not a or not b:
            continue
        aa = 100 * np.mean([not r["wrong"] for r in a])
        bb = 100 * np.mean([not r["wrong"] for r in b])
        print(f"  {Y:<8.1f}{aa:>9.1f}%{len(a):>7}{bb:>11.1f}%{len(b):>7}{bb-aa:>+7.1f}")


if __name__ == "__main__":
    main()
