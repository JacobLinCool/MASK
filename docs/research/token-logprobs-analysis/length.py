#!/usr/bin/env python3
"""Do errors concentrate in short / low-content segments, and is length usable as a signal?

Measures:
  1. error rate by duration band, and by text length
  2. error rate on filler / backchannel segments specifically
  3. whether length adds predictive power BEYOND disagreement (stratified)
  4. what share of speech TIME those errors actually represent
  5. whether a length-aware auto-fix policy beats the flat one
"""
import sys, os, re, json, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from review import SETS, enrich
from evaluate import prepare
from analyze import max_weight_map

FILLER_EN = {"uh", "um", "mm", "hmm", "mhm", "mmhmm", "mm-hmm", "uh-huh", "huh", "yeah",
             "yep", "yes", "no", "okay", "ok", "right", "sure", "oh", "ah", "well",
             "exactly", "true", "hmm.", "test", "hello", "so", "and", "but"}
FILLER_ZH = set("嗯呃啊哦喔對是好唉誒欸嘿哈噢呀吧呢咯囉喂")


def clean(text):
    return re.sub(r"^\[S\d+\]\s*", "", text or "").strip()


def is_filler(text):
    t = clean(text)
    if not t:
        return True
    stripped = re.sub(r"[^\w一-鿿]", "", t)
    if not stripped:
        return True
    if re.search(r"[一-鿿]", stripped):          # Chinese
        return len(stripped) <= 3 and all(c in FILLER_ZH for c in stripped)
    words = [w for w in re.findall(r"[a-zA-Z'-]+", t.lower())]
    return len(words) <= 3 and all(w in FILLER_EN for w in words)


def content_len(text):
    t = clean(text)
    if re.search(r"[一-鿿]", t):
        return len(re.sub(r"[^一-鿿]", "", t))
    return len(re.findall(r"[a-zA-Z'-]+", t))


def band(v, edges):
    for i, e in enumerate(edges):
        if v < e:
            return i
    return len(edges)


def margin(r):
    e = sorted(r["cand_emb"].values(), reverse=True)
    return (e[0] - e[1]) if len(e) > 1 else 1.0


def top1(r):
    return max(r["cand_emb"], key=r["cand_emb"].get) if r["cand_emb"] else None


def main():
    allr = []
    per_rec = []
    for name, jp, rt, wv in SETS:
        rows, mapping = prepare(name, jp, rt, wv)
        rows = enrich(rows, jp, mapping)
        segs = json.load(open(jp))["segments"]
        # rows were built by zipping segments with labels, skipping ones with no truth;
        # re-attach text by matching start time
        by_start = {round(s["start"], 2): s.get("text", "") for s in segs}
        for r in rows:
            r["text"] = by_start.get(round(r["start"], 2), "")
        allr += rows
        per_rec.append((name, rows, mapping))

    n = len(allr)
    print(f"合計 n={n}，錯誤率 {100*np.mean([r['wrong'] for r in allr]):.1f}%\n")

    DUR = [0.5, 1.0, 2.0, 5.0, 10.0]
    lbl = ["<0.5s", "0.5–1s", "1–2s", "2–5s", "5–10s", "≥10s"]
    print("【1. 依片段長度】")
    print(f"{'長度':<10}{'n':>6}{'錯誤率':>9}{'佔總時長':>10}{'佔總錯誤':>10}")
    tot_dur = sum(r["dur"] for r in allr)
    tot_err = sum(1 for r in allr if r["wrong"])
    for i, L in enumerate(lbl):
        g = [r for r in allr if band(r["dur"], DUR) == i]
        if not g:
            continue
        e = sum(1 for r in g if r["wrong"])
        print(f"{L:<10}{len(g):>6}{100*e/len(g):>8.1f}%"
              f"{100*sum(r['dur'] for r in g)/tot_dur:>9.1f}%{100*e/tot_err:>9.1f}%")

    print("\n【2. 依實際內容長度（中文字數／英文詞數）】")
    CL = [1, 3, 6, 12, 25]
    cl_lbl = ["0", "1–2", "3–5", "6–11", "12–24", "≥25"]
    print(f"{'內容長度':<10}{'n':>6}{'錯誤率':>9}")
    for i, L in enumerate(cl_lbl):
        g = [r for r in allr if band(content_len(r["text"]), CL) == i]
        if not g:
            continue
        print(f"{L:<10}{len(g):>6}{100*np.mean([r['wrong'] for r in g]):>8.1f}%")

    print("\n【3. Filler / backchannel】")
    fil = [r for r in allr if is_filler(r["text"])]
    non = [r for r in allr if not is_filler(r["text"])]
    print(f"  filler   n={len(fil):>4}  錯誤率 {100*np.mean([r['wrong'] for r in fil]):.1f}%"
          f"  中位長度 {np.median([r['dur'] for r in fil]):.2f}s"
          f"  佔總錯誤 {100*sum(1 for r in fil if r['wrong'])/tot_err:.1f}%")
    print(f"  非filler n={len(non):>4}  錯誤率 {100*np.mean([r['wrong'] for r in non]):.1f}%"
          f"  中位長度 {np.median([r['dur'] for r in non]):.2f}s")
    ex = [clean(r["text"])[:28] for r in fil if r["wrong"]][:12]
    print(f"  錯誤的 filler 例：{ex}")

    print("\n【4. 長度是否在『不一致』之外還有資訊？】")
    print(f"{'長度':<10}{'一致 err%':>12}{'不一致 err%':>13}{'一致 n':>9}{'不一致 n':>9}")
    for i, L in enumerate(lbl):
        g = [r for r in allr if band(r["dur"], DUR) == i]
        a = [r for r in g if not r["dis_flag"]]
        b = [r for r in g if r["dis_flag"]]
        if not a or not b:
            continue
        print(f"{L:<10}{100*np.mean([r['wrong'] for r in a]):>11.1f}%"
              f"{100*np.mean([r['wrong'] for r in b]):>12.1f}%{len(a):>9}{len(b):>9}")

    print("\n【5. 長度感知的自動修正（是否勝過一律 margin≥0.10）】")
    print(f"{'錄音':<12}{'MOSS':>8}{'flat m≥.10':>12}{'略過<0.5s':>12}{'略過<1s':>11}{'短段更嚴':>11}")
    accs = {k: [] for k in ("flat", "skip05", "skip1", "strict")}
    base = []
    for name, rows, mapping in per_rec:
        nn = len(rows)

        def acc(pred):
            mp = max_weight_map([(p, r["truth"], r["dur"]) for p, r in zip(pred, rows) if p],
                                None, None)
            return 100 * sum(1 for p, r in zip(pred, rows) if mp.get(p) == r["truth"]) / nn

        def policy(fn):
            return [fn(r) for r in rows]

        def flat(r):
            ok = (r["dis_flag"] or r["conf_flag"]) and r["cand_emb"] and margin(r) >= 0.10
            return top1(r) if ok else r["label"]

        def skip(minimum):
            def f(r):
                ok = ((r["dis_flag"] or r["conf_flag"]) and r["cand_emb"]
                      and margin(r) >= 0.10 and r["dur"] >= minimum)
                return top1(r) if ok else r["label"]
            return f

        def strict(r):
            thr = 0.20 if r["dur"] < 1.0 else 0.10
            ok = (r["dis_flag"] or r["conf_flag"]) and r["cand_emb"] and margin(r) >= thr
            return top1(r) if ok else r["label"]

        b = acc([r["label"] for r in rows]); base.append(b)
        v = [acc(policy(flat)), acc(policy(skip(0.5))), acc(policy(skip(1.0))), acc(policy(strict))]
        for k, x in zip(("flat", "skip05", "skip1", "strict"), v):
            accs[k].append(x)
        print(f"{name:<12}{b:>7.1f}%{v[0]:>11.1f}%{v[1]:>11.1f}%{v[2]:>10.1f}%{v[3]:>10.1f}%")
    print(f"{'平均':<12}{np.mean(base):>7.1f}%" +
          "".join(f"{np.mean(accs[k]):>11.1f}%" for k in ("flat", "skip05", "skip1")) +
          f"{np.mean(accs['strict']):>10.1f}%")


if __name__ == "__main__":
    main()
