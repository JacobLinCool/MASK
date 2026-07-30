#!/usr/bin/env python3
"""When MOSS and the embedding disagree, who is right — and does confidence tell us?

The confidence-gated hybrid failed. This asks the prior question: across ALL segments
(not just low-confidence ones), how often do the two independent signals disagree, and
is either one systematically right there? That determines whether any joint rule can help.
"""
import json, sys, math, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import load_rttm, dominant_speaker, parse_labels, max_weight_map
from pyannote.audio import Inference, Model
from pyannote.core import Segment

BASE = "/Users/jacoblincool/Documents/GitHub/MILK Transcribe/experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/aishell4_r002_holdouts"
SC = os.path.dirname(os.path.abspath(__file__))
CONF, FIT_MIN_DUR = 0.9, 1.5


def run(stem, rid):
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

    cache = f"{SC}/{stem}.emb.npz"
    if os.path.exists(cache):
        vecs = [None if np.all(v == 0) else v for v in np.load(cache)["v"]]
    else:
        inf = Inference(Model.from_pretrained(
            "pyannote/wespeaker-voxceleb-resnet34-LM"), window="whole")
        vecs = []
        for r in rows:
            try:
                v = np.asarray(inf.crop(f"{BASE}/audio/{rid}.wav",
                                        Segment(r["start"], r["end"]))).reshape(-1)
                vecs.append(v / (np.linalg.norm(v) + 1e-9))
            except Exception:
                vecs.append(None)
        np.savez(cache, v=np.array([np.zeros(256) if v is None else v for v in vecs]))

    acc = {}
    for r, v in zip(rows, vecs):
        if v is not None and r["p"] >= CONF and r["dur"] >= FIT_MIN_DUR:
            acc.setdefault(r["label"], []).append(v)
    cents = {k: np.mean(v, 0) / (np.linalg.norm(np.mean(v, 0)) + 1e-9) for k, v in acc.items()}

    mapping = max_weight_map([(r["label"], r["truth"], r["dur"]) for r in rows], None, None)
    stats = {"agree_ok": 0, "agree_bad": 0, "dis_moss": 0, "dis_emb": 0, "dis_both_bad": 0}
    dis_conf, dis_lo = [], 0
    for r, v in zip(rows, vecs):
        if v is None or not cents:
            continue
        emb = max(cents, key=lambda k: float(np.dot(v, cents[k])))
        m_ok = mapping.get(r["label"]) == r["truth"]
        e_ok = mapping.get(emb) == r["truth"]
        if emb == r["label"]:
            stats["agree_ok" if m_ok else "agree_bad"] += 1
        else:
            dis_conf.append(r["p"])
            if r["p"] < CONF:
                dis_lo += 1
            if m_ok and not e_ok:
                stats["dis_moss"] += 1
            elif e_ok and not m_ok:
                stats["dis_emb"] += 1
            else:
                stats["dis_both_bad"] += 1
    n = sum(stats.values())
    dis = n - stats["agree_ok"] - stats["agree_bad"]
    print(f"\n=== {rid} (n={n}) ===")
    print(f"  一致 {stats['agree_ok']+stats['agree_bad']} ({100*(stats['agree_ok']+stats['agree_bad'])/n:.0f}%)"
          f"：其中對 {stats['agree_ok']}、錯 {stats['agree_bad']}"
          f"  → 一致時正確率 {100*stats['agree_ok']/(stats['agree_ok']+stats['agree_bad']):.1f}%")
    print(f"  不一致 {dis} ({100*dis/n:.0f}%)："
          f"MOSS 對 {stats['dis_moss']}、聲紋對 {stats['dis_emb']}、都錯 {stats['dis_both_bad']}")
    if dis:
        print(f"    → 不一致時：MOSS {100*stats['dis_moss']/dis:.0f}% vs 聲紋 {100*stats['dis_emb']/dis:.0f}%")
        print(f"    → 不一致段落中低信心佔 {dis_lo}/{dis} ({100*dis_lo/dis:.0f}%)"
              f"；不一致段落 median p={np.median(dis_conf):.4f}")
    # 「一致」能不能當高可信度的憑證？
    print(f"  [用途] 兩者一致可視為高可信：涵蓋 {100*(n-dis)/n:.0f}% 段落、正確率 "
          f"{100*stats['agree_ok']/(stats['agree_ok']+stats['agree_bad']):.1f}%")


if __name__ == "__main__":
    for s, r in [("aishell_r002_s01s02", "aishell4-20200708-r002-s01-s02-first-hour"),
                 ("aishell_r002_s03s04", "aishell4-20200708-r002-s03-s04-first-hour")]:
        run(s, r)
