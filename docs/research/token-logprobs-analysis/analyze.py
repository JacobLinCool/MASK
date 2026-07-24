#!/usr/bin/env python3
"""Does MOSS's speaker-label logprob predict real diarization errors?

Inputs: the CLI's JSON output (segments + token_logprobs) and the corpus RTTM.
Method:
  1. Walk the token stream; each "[S" (42474) starts a speaker label. The digit
     immediately before "]" (60) is the discriminative position -- its distribution
     over digit tokens IS the model's speaker posterior for that segment.
  2. The Nth speaker label belongs to the Nth emitted segment (same order).
  3. Assign each segment a ground-truth speaker: whichever RTTM speaker overlaps the
     segment's time span most.
  4. Map MOSS labels -> ground-truth speakers by global max-weight assignment
     (same convention as the frozen mask_speaker_attribution_accuracy_v1 metric).
  5. A segment is CORRECT when its mapped speaker equals its ground-truth speaker.
  6. Compare confidence on correct vs wrong segments, and test whether the
     runner-up label points at the true speaker.
"""
import json, sys, math
from collections import defaultdict

SB = 42474           # "[S"
RB = 60              # "]"
DIGITS = {15 + i: str(i) for i in range(10)}   # '0'..'9'


def load_rttm(path):
    turns = []
    for line in open(path):
        f = line.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            turns.append((float(f[3]), float(f[3]) + float(f[4]), f[7]))
    return turns


def dominant_speaker(turns, start, end):
    """Ground-truth speaker with the most overlap in [start, end]."""
    best, best_ov = None, 0.0
    for ts, te, spk in turns:
        ov = min(end, te) - max(start, ts)
        if ov > best_ov:
            best, best_ov = spk, ov
    return best, best_ov


def parse_labels(steps):
    """Return one record per emitted speaker label, in order."""
    out = []
    i = 0
    while i < len(steps):
        if steps[i]["token"] != SB:
            i += 1
            continue
        j = i + 1
        digit_positions = []
        while j < len(steps) and steps[j]["token"] != RB and steps[j]["token"] in DIGITS:
            digit_positions.append(j)
            j += 1
        if digit_positions:
            disc = digit_positions[-1]          # last digit = discriminative
            label = "S" + "".join(DIGITS[steps[p]["token"]] for p in digit_positions)
            dist = {}
            for cand in steps[disc]["top"]:
                if cand["token"] in DIGITS:
                    dist[DIGITS[cand["token"]]] = cand["logprob"]
            out.append({
                "label": label,
                "chosen_digit": DIGITS[steps[disc]["token"]],
                "logprob": steps[disc]["logprob"],
                "digit_logprobs": dist,
            })
        i = j + 1
    return out


def max_weight_map(pairs, labels, truths):
    """Greedy global one-to-one label->truth assignment by overlap seconds."""
    weight = defaultdict(float)
    for lab, tru, dur in pairs:
        if tru is not None:
            weight[(lab, tru)] += dur
    mapping, used_l, used_t = {}, set(), set()
    for (lab, tru), w in sorted(weight.items(), key=lambda kv: -kv[1]):
        if lab in used_l or tru in used_t:
            continue
        mapping[lab] = tru
        used_l.add(lab); used_t.add(tru)
    return mapping


def main(json_path, rttm_path):
    data = json.load(open(json_path))
    steps = data.get("token_logprobs") or []
    segments = data.get("segments") or []
    turns = load_rttm(rttm_path)

    labels = parse_labels(steps)
    print(f"segments={len(segments)}  parsed_labels={len(labels)}  tokens={len(steps)}")
    n = min(len(segments), len(labels))
    if n == 0:
        print("!! nothing to align"); return

    rows = []
    for k in range(n):
        seg, lab = segments[k], labels[k]
        start, end = seg["start"], seg["end"]
        truth, ov = dominant_speaker(turns, start, end)
        rows.append({**lab, "start": start, "end": end, "truth": truth,
                     "dur": max(0.0, end - start), "overlap": ov})

    mapping = max_weight_map(
        [(r["label"], r["truth"], r["dur"]) for r in rows], None, None)
    print("label -> ground truth:", dict(sorted(mapping.items())))

    scored = [r for r in rows if r["truth"] is not None]
    for r in scored:
        r["correct"] = mapping.get(r["label"]) == r["truth"]

    n_correct = sum(r["correct"] for r in scored)
    print(f"\nscored segments: {len(scored)}   correct: {n_correct} "
          f"({100*n_correct/len(scored):.1f}%)")

    def stats(rs, name):
        if not rs:
            print(f"  {name}: (none)"); return
        ps = sorted(math.exp(r["logprob"]) for r in rs)
        med = ps[len(ps)//2]
        print(f"  {name}: n={len(rs)}  p_median={med:.6f}  "
              f"p_min={ps[0]:.6f}  frac(p<0.99)={sum(1 for p in ps if p<0.99)/len(ps):.3f}  "
              f"frac(p<0.9)={sum(1 for p in ps if p<0.9)/len(ps):.3f}")

    print("\n[confidence at the speaker-digit position]")
    stats([r for r in scored if r["correct"]], "correct  ")
    stats([r for r in scored if not r["correct"]], "incorrect")

    # Does the runner-up point at the truth?
    inv = {v: k for k, v in mapping.items()}
    hits = tot = 0
    for r in scored:
        if r["correct"]:
            continue
        true_label = inv.get(r["truth"])
        if not true_label:
            continue
        tot += 1
        ranked = sorted(r["digit_logprobs"].items(), key=lambda kv: -kv[1])
        runner = [d for d, _ in ranked if d != r["chosen_digit"]][:1]
        if runner and true_label.endswith(runner[0]):
            hits += 1
    if tot:
        print(f"\n[on wrong segments] runner-up digit == true speaker: {hits}/{tot} "
              f"({100*hits/tot:.1f}%)")

    # Off-diagonal mass, in log space (p is saturated; magnitudes matter)
    print("\n[off-diagonal mass, log10 p of the best non-chosen digit]")
    buckets = defaultdict(int)
    for r in scored:
        others = [lp for d, lp in r["digit_logprobs"].items() if d != r["chosen_digit"]]
        if not others:
            continue
        best = max(others) / math.log(10)
        b = "<-12" if best < -12 else f"{int(best)//3*3}"
        buckets[b] += 1
    for b, c in sorted(buckets.items(), key=lambda kv: str(kv[0])):
        print(f"  log10 ~ {b}: {c}")

    # Confusion: mass exchanged between label pairs
    print("\n[label confusion: mean log10 mass placed on each other label]")
    conf = defaultdict(list)
    for r in scored:
        for d, lp in r["digit_logprobs"].items():
            if d != r["chosen_digit"]:
                conf[(r["label"], "S0" + d)].append(lp / math.log(10))
    top = sorted(conf.items(), key=lambda kv: -sum(kv[1]) / len(kv[1]))[:10]
    for (a, b), v in top:
        print(f"  {a} -> {b}: mean log10={sum(v)/len(v):.2f}  n={len(v)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
