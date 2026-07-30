#!/usr/bin/env python3
"""Can speaker embeddings fix what MOSS's own confidence flags?

Hypothesis: MOSS's label and a wespeaker embedding are independent signals. MOSS is
right ~97% of the time when confident, so confident segments are good centroid
material. At low-confidence segments, the embedding may know better.

Measured strategies (all against RTTM ground truth):
  moss_only     - MOSS's label as-is (baseline)
  emb_only      - nearest centroid for every segment
  hybrid_conf   - MOSS when p>=0.9, else nearest centroid
  hybrid_margin - MOSS unless embedding disagrees AND is much closer
"""
import json, sys, math, os, warnings
import numpy as np, torch
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import load_rttm, dominant_speaker, parse_labels, max_weight_map
from pyannote.audio import Inference, Model
from pyannote.core import Segment

BASE = "/Users/jacoblincool/Documents/GitHub/MILK Transcribe/experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/aishell4_r002_holdouts"
SC = os.path.dirname(os.path.abspath(__file__))
FIT_MIN_DUR = 1.5          # only fit centroids on reliable-length segments
CONF = 0.9


def build_rows(stem, rid):
    data = json.load(open(f"{SC}/{stem}.json"))
    turns = load_rttm(f"{BASE}/rttm/{rid}.rttm")
    labels = parse_labels(data["token_logprobs"])
    rows = []
    for seg, lab in zip(data["segments"], labels):
        truth, _ = dominant_speaker(turns, seg["start"], seg["end"])
        if truth is None:
            continue
        rows.append({**lab, "start": seg["start"], "end": seg["end"],
                     "dur": max(0.0, seg["end"] - seg["start"]),
                     "truth": truth, "p": math.exp(lab["logprob"])})
    return rows


def embed_all(rows, wav):
    model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
    inf = Inference(model, window="whole")
    out = []
    for i, r in enumerate(rows):
        if r["dur"] < 0.35:
            out.append(None); continue
        try:
            v = inf.crop(wav, Segment(r["start"], r["end"]))
            v = np.asarray(v).reshape(-1)
            out.append(v / (np.linalg.norm(v) + 1e-9))
        except Exception:
            out.append(None)
        if (i + 1) % 100 == 0:
            print(f"    embedded {i+1}/{len(rows)}", flush=True)
    return out


def centroids(rows, vecs, use):
    acc = {}
    for r, v, ok in zip(rows, vecs, use):
        if v is None or not ok:
            continue
        acc.setdefault(r["label"], []).append(v)
    cents = {}
    for lab, vs in acc.items():
        m = np.mean(vs, axis=0)
        cents[lab] = m / (np.linalg.norm(m) + 1e-9)
    return cents


def nearest(v, cents):
    best, best_s = None, -2.0
    order = []
    for lab, c in cents.items():
        s = float(np.dot(v, c))
        order.append((s, lab))
        if s > best_s:
            best, best_s = lab, s
    order.sort(reverse=True)
    margin = order[0][0] - order[1][0] if len(order) > 1 else 1.0
    return best, best_s, margin


def score(rows, pred_labels, name):
    """Map predicted labels -> truth globally, then measure accuracy."""
    pairs = [(p, r["truth"], r["dur"]) for p, r in zip(pred_labels, rows) if p]
    mapping = max_weight_map(pairs, None, None)
    ok = sum(1 for p, r in zip(pred_labels, rows) if mapping.get(p) == r["truth"])
    okd = sum(r["dur"] for p, r in zip(pred_labels, rows) if mapping.get(p) == r["truth"])
    totd = sum(r["dur"] for r in rows)
    print(f"  {name:<16} segment acc={100*ok/len(rows):5.1f}%   time-weighted acc={100*okd/totd:5.1f}%")
    return ok / len(rows)


def run(stem, rid):
    wav = f"{BASE}/audio/{rid}.wav"
    rows = build_rows(stem, rid)
    print(f"\n=== {rid}  ({len(rows)} segments) ===")
    print("  computing embeddings…", flush=True)
    vecs = embed_all(rows, wav)
    n_emb = sum(1 for v in vecs if v is not None)
    print(f"  embeddings: {n_emb}/{len(rows)}")

    # Centroids fitted ONLY on confident, long-enough segments (trust MOSS there)
    use = [(r["p"] >= CONF and r["dur"] >= FIT_MIN_DUR) for r in rows]
    cents = centroids(rows, vecs, use)
    print(f"  centroids from {sum(use)} confident+long segments over {len(cents)} labels")

    emb_pred, emb_margin = [], []
    for r, v in zip(rows, vecs):
        if v is None or not cents:
            emb_pred.append(None); emb_margin.append(0.0); continue
        lab, s, m = nearest(v, cents)
        emb_pred.append(lab); emb_margin.append(m)

    moss = [r["label"] for r in rows]
    hyb_conf = [(r["label"] if r["p"] >= CONF or e is None else e)
                for r, e in zip(rows, emb_pred)]

    print("\n  [strategy accuracy]")
    a_moss = score(rows, moss, "moss_only")
    a_emb = score(rows, [e or r["label"] for e, r in zip(emb_pred, rows)], "emb_only")
    a_hyb = score(rows, hyb_conf, "hybrid_conf")

    # margin-gated: only override when embedding is confidently different
    for mg in (0.05, 0.10, 0.15):
        hyb = []
        for r, e, m in zip(rows, emb_pred, emb_margin):
            hyb.append(e if (r["p"] < CONF and e and m >= mg) else r["label"])
        score(rows, hyb, f"hybrid_m{mg:.2f}")

    # Diagnostic: on low-confidence segments only, who is right?
    lo = [(r, e) for r, e, v in zip(rows, emb_pred, vecs) if r["p"] < CONF and e and v is not None]
    if lo:
        pairs = [(r["label"], r["truth"], r["dur"]) for r in rows]
        mp = max_weight_map(pairs, None, None)
        moss_ok = sum(1 for r, e in lo if mp.get(r["label"]) == r["truth"])
        emb_ok = sum(1 for r, e in lo if mp.get(e) == r["truth"])
        agree = sum(1 for r, e in lo if e == r["label"])
        print(f"\n  [低信心段落 n={len(lo)}] MOSS 對={moss_ok}  聲紋對={emb_ok}  兩者一致={agree}")
    return a_moss, a_emb, a_hyb


if __name__ == "__main__":
    for stem, rid in [("aishell_r002_s01s02", "aishell4-20200708-r002-s01-s02-first-hour"),
                      ("aishell_r002_s03s04", "aishell4-20200708-r002-s03-s04-first-hour")]:
        run(stem, rid)
