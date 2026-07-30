#!/usr/bin/env python3
"""How good is speaker-label logprob as an ERROR DETECTOR?

If a reviewer only inspects the segments MILK Transcribe flags, how much of the real
attribution error do they find, and how much of the recording must they read?
"""
import json, sys, math
from collections import defaultdict
sys.path.insert(0, __import__("os").path.dirname(__file__))
from analyze import load_rttm, dominant_speaker, parse_labels, max_weight_map


def main(json_path, rttm_path):
    data = json.load(open(json_path))
    steps, segments = data["token_logprobs"], data["segments"]
    turns = load_rttm(rttm_path)
    labels = parse_labels(steps)

    rows = []
    for seg, lab in zip(segments, labels):
        truth, _ = dominant_speaker(turns, seg["start"], seg["end"])
        if truth is None:
            continue
        rows.append({**lab, "start": seg["start"], "end": seg["end"],
                     "dur": max(0.0, seg["end"] - seg["start"]), "truth": truth})

    mapping = max_weight_map([(r["label"], r["truth"], r["dur"]) for r in rows], None, None)
    for r in rows:
        r["correct"] = mapping.get(r["label"]) == r["truth"]
        r["p"] = math.exp(r["logprob"])

    total_dur = sum(r["dur"] for r in rows)
    err_dur = sum(r["dur"] for r in rows if not r["correct"])
    n_err = sum(1 for r in rows if not r["correct"])
    print(f"segments={len(rows)}  errors={n_err} ({100*n_err/len(rows):.1f}%)")
    print(f"speech={total_dur:.0f}s  error-speech={err_dur:.0f}s "
          f"({100*err_dur/total_dur:.1f}%)\n")

    print(f"{'threshold':>12} {'flagged':>8} {'%time':>7} {'errors found':>13} {'recall':>7} {'precision':>10} {'lift':>6}")
    base = n_err / len(rows)
    for thr in [0.999999, 0.9999, 0.999, 0.99, 0.95, 0.9, 0.7]:
        fl = [r for r in rows if r["p"] < thr]
        if not fl:
            continue
        found = sum(1 for r in fl if not r["correct"])
        fl_dur = sum(r["dur"] for r in fl)
        prec = found / len(fl)
        print(f"{thr:>12} {len(fl):>8} {100*fl_dur/total_dur:>6.1f}% "
              f"{found:>7}/{n_err:<5} {100*found/n_err:>6.1f}% {100*prec:>9.1f}% "
              f"{prec/base:>5.1f}x")

    # Second signal: how much mass sat on the runner-up (log10)
    print("\n[runner-up mass as detector]")
    for r in rows:
        others = [lp for d, lp in r["digit_logprobs"].items() if d != r["chosen_digit"]]
        r["gap"] = (max(others) / math.log(10)) if others else -99
    print(f"{'log10 mass >':>13} {'flagged':>8} {'errors':>8} {'recall':>7} {'precision':>10} {'lift':>6}")
    for thr in [-1, -2, -3, -4, -5, -6]:
        fl = [r for r in rows if r["gap"] > thr]
        if not fl:
            continue
        found = sum(1 for r in fl if not r["correct"])
        prec = found / len(fl)
        print(f"{thr:>13} {len(fl):>8} {found:>8} {100*found/n_err:>6.1f}% "
              f"{100*prec:>9.1f}% {prec/base:>5.1f}x")

    # Does the model hint at speakers that do not exist? (S08 with 7 real speakers)
    ghost = defaultdict(int)
    real = set(mapping.keys())
    for r in rows:
        for d in r["digit_logprobs"]:
            lab = "S0" + d
            if lab not in real and r["digit_logprobs"][d] > math.log(1e-4):
                ghost[lab] += 1
    if ghost:
        print(f"\n[speaker-count uncertainty] mass >1e-4 on non-existent labels: {dict(ghost)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
