import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

TASKS = ["hazard-category", "product-category", "hazard", "product"]
PARENT = {"hazard": "hazard-category", "product": "product-category"}
SPLIT_FILE = {"val": "valid", "test": "test"}
CAND_THRESHOLD, CAND_TOP_K, CAND_MAX = 0.5, 5, 15

def macro_f1(y, p):
    if len(y) == 0:
        return 0.0
    n = int(max(y.max(), p.max())) + 1
    tp = np.bincount(y[y == p], minlength=n)
    denom = np.bincount(p, minlength=n) + np.bincount(y, minlength=n)
    m = denom > 0
    return float(np.mean(2 * tp[m] / denom[m]))


def official_score(h_true, p_true, h_pred, p_pred):
    ok = h_pred == h_true
    return (macro_f1(h_true, h_pred) + (macro_f1(p_true[ok], p_pred[ok]) if ok.any() else 0.0)) / 2

ST1_TASKS = ("hazard-category", "product-category")

class Artifacts:
    def __init__(self, out_dir, splits=None, llm_st1_dir=None):
        self.splits = list(splits or SPLIT_FILE)
        out = Path(out_dir)
        read = lambda name: pd.read_parquet(out / "01_clean" / f"{name}.parquet").reset_index(drop=True)
        self.train = read("train")
        self.gold = {s: read(SPLIT_FILE[s]) for s in self.splits}
        self.labels, self.probs, self.llm, self.vocab = {}, {}, {}, {t: {} for t in TASKS}
        for t in TASKS:
            d = out / "03_encoder" / t
            self.labels[t] = json.loads((d / "labels.json").read_text())
            for s in self.splits:
                self.probs[(t, s)] = np.load(d / f"probs_{s}.npy").astype(np.float32)
                recs = {}
                llm_dir = Path(llm_st1_dir) if (llm_st1_dir and t in ST1_TASKS) else out / "04_llm"
                with open(llm_dir / f"{t}_{s}.jsonl") as f:
                    for line in f:
                        r = json.loads(line)
                        recs[int(r["sample_id"])] = r["prediction"]
                ids = self.gold[s]["sample_id"].astype(int)
                missing = [i for i in ids if i not in recs]
                if missing:
                    raise SystemExit(f"{t}/{s}: {len(missing)} samples without LLM output in {llm_dir}; finish the LLM run first")
                self.llm[(t, s)] = np.array([recs[i] for i in ids])
        self.cat_of, self.ambiguous = {}, {}
        for child, parent in PARENT.items():
            g = self.train.groupby(child)[parent]
            self.cat_of[child] = g.agg(lambda x: x.mode().iloc[0]).to_dict()
            self.ambiguous[child] = set(g.nunique()[lambda x: x > 1].index)

    def enc(self, task, values):
        v = self.vocab[task]
        return np.array([v.setdefault(x, len(v)) for x in values], dtype=np.int64)

def bert_top1(A, s):
    return {t: np.array(A.labels[t])[A.probs[(t, s)].argmax(1)] for t in TASKS}


def llm_only(A, s):
    return {t: A.llm[(t, s)] for t in TASKS}


def hybrid(A, s):
    b, l = bert_top1(A, s), llm_only(A, s)
    return {"hazard-category": b["hazard-category"], "product-category": b["product-category"],
            "hazard": l["hazard"], "product": l["product"]}


def gated(A, s, taus):
    b, l = bert_top1(A, s), llm_only(A, s)
    return {t: np.where(A.probs[(t, s)].max(1) < taus[t], l[t], b[t]) for t in TASKS}


def llm_share(A, s, taus):
    return {t: float((A.probs[(t, s)].max(1) < taus[t]).mean()) for t in TASKS}


def constrained_top1(A, s, child, parent_pred):
    labels, probs = A.labels[child], A.probs[(child, s)]
    cats = np.array([A.cat_of[child].get(l, "") for l in labels])
    free = np.array([l in A.ambiguous[child] for l in labels])
    out = []
    for i, c in enumerate(parent_pred):
        mask = (cats == c) | free
        out.append(labels[int(np.argmax(np.where(mask, probs[i], -1.0)))] if mask.any()
                   else labels[int(probs[i].argmax())])
    return np.array(out)


def enforce_hierarchy(A, s, preds):
    out = dict(preds)
    for child, parent in PARENT.items():
        fixed = constrained_top1(A, s, child, preds[parent])
        ok = np.array([(A.cat_of[child].get(p) == c) or (p in A.ambiguous[child])
                       for p, c in zip(preds[child], preds[parent])])
        out[child] = np.where(ok, preds[child], fixed)
    return out


def tune_taus(A):
    grid = np.r_[0.0, np.arange(0.1, 1.0, 0.05), 1.01]
    gold = A.gold["val"]
    taus, curves = {}, {}
    for t in TASKS:
        y = A.enc(t, gold[t])
        scores = [macro_f1(y, A.enc(t, gated(A, "val", {**{k: 0.0 for k in TASKS}, t: g})[t])) for g in grid]
        taus[t] = float(grid[int(np.argmax(scores))])
        curves[t] = list(zip(grid.round(2).tolist(), np.round(scores, 4).tolist()))
    return taus, curves


def tune_taus_official(A):
    grid = np.r_[0.0, np.arange(0.1, 1.0, 0.05), 1.01]
    y = {t: A.enc(t, A.gold["val"][t]) for t in TASKS}
    b, l = bert_top1(A, "val"), llm_only(A, "val")
    cache = {}

    def pred(t, g):
        if (t, g) not in cache:
            cache[(t, g)] = A.enc(t, np.where(A.probs[(t, "val")].max(1) < g, l[t], b[t]))
        return cache[(t, g)]

    taus, curves = {}, {}
    for h, p in (("hazard-category", "product-category"), ("hazard", "product")):
        best_sc, best = -1.0, (0.0, 0.0)
        for gh in grid:
            for gp in grid:
                sc = official_score(y[h], y[p], pred(h, gh), pred(p, gp))
                if sc > best_sc + 1e-12:
                    best_sc, best = sc, (gh, gp)
        taus[h], taus[p] = float(best[0]), float(best[1])
        curves[h] = curves[p] = [("best official validation score", round(best_sc, 4))]
    return taus, curves


def build_systems(A, s, taus):
    b = bert_top1(A, s)
    systems = {
        "BERT top-1": b,
        "BERT + LLM": llm_only(A, s),
        "Hybrid (ST1: BERT, ST2: BERT+LLM)": hybrid(A, s),
        "Gated LLM (tau tuned on val)": gated(A, s, taus),
    }
    bh = dict(b)
    for child, parent in PARENT.items():
        bh[child] = constrained_top1(A, s, child, b[parent])
    systems["BERT + hierarchy"] = bh
    systems["Gated LLM + hierarchy"] = enforce_hierarchy(A, s, systems["Gated LLM (tau tuned on val)"])
    return systems

def st_scores(A, preds, gold, idx=None):
    e = {t: (A.enc(t, gold[t]), A.enc(t, preds[t])) for t in TASKS}
    if idx is not None:
        e = {t: (y[idx], p[idx]) for t, (y, p) in e.items()}
    return (official_score(e["hazard-category"][0], e["product-category"][0], e["hazard-category"][1], e["product-category"][1]),
            official_score(e["hazard"][0], e["product"][0], e["hazard"][1], e["product"][1]))

def bootstrap(A, systems, gold, base="BERT top-1", B=1000, seed=42):
    rng = np.random.default_rng(seed)
    enc = {n: {t: A.enc(t, p[t]) for t in TASKS} for n, p in systems.items()}
    y = {t: A.enc(t, gold[t]) for t in TASKS}
    n = len(gold)
    draws = {name: np.zeros((B, 2)) for name in systems}
    for b in range(B):
        idx = rng.integers(0, n, n)
        for name in systems:
            e = enc[name]
            draws[name][b] = (
                official_score(y["hazard-category"][idx], y["product-category"][idx], e["hazard-category"][idx], e["product-category"][idx]),
                official_score(y["hazard"][idx], y["product"][idx], e["hazard"][idx], e["product"][idx]))
    rows = []
    for name in systems:
        pt = st_scores(A, systems[name], gold)
        row = {"system": name}
        for k, st in enumerate(("ST1", "ST2")):
            lo, hi = np.percentile(draws[name][:, k], [2.5, 97.5])
            d = draws[name][:, k] - draws[base][:, k]
            dlo, dhi = np.percentile(d, [2.5, 97.5])
            row[st] = round(pt[k], 4)
            row[f"{st} 95% CI"] = f"[{lo:.3f}, {hi:.3f}]"
            row[f"{st} diff vs base"] = "-" if name == base else f"{pt[k] - st_scores(A, systems[base], gold)[k]:+.4f} [{dlo:+.3f}, {dhi:+.3f}]"
        rows.append(row)
    return pd.DataFrame(rows)


def candidate_ceiling(A, s):
    rows = []
    for t in TASKS:
        labels, probs, gold = A.labels[t], A.probs[(t, s)], A.gold[s][t].tolist()
        known = set(labels)
        hit = []
        for row, g in zip(probs, gold):
            order = np.argsort(-row)
            above = [i for i in order if row[i] > CAND_THRESHOLD]
            hit.append(g in {labels[i] for i in (above or list(order[:CAND_TOP_K]))[:CAND_MAX]})
        rows.append({"task": t, "split": s, "candidate_recall": round(float(np.mean(hit)), 4),
                     "ceiling (gold label seen in training)": round(float(np.mean([g in known for g in gold])), 4)})
    return pd.DataFrame(rows)


def per_class(A, s, task, preds_a, preds_b, names=("bert", "llm")):
    y, a, b = A.enc(task, A.gold[s][task]), A.enc(task, preds_a), A.enc(task, preds_b)
    inv = {v: k for k, v in A.vocab[task].items()}
    f1 = lambda y, p, c: (lambda tp, d: 2 * tp / d if d else np.nan)(int(((y == c) & (p == c)).sum()), int((y == c).sum() + (p == c).sum()))
    rows = [{"class": inv[c], "support": int((y == c).sum()), f"f1_{names[0]}": f1(y, a, c), f"f1_{names[1]}": f1(y, b, c)}
            for c in np.unique(y)]
    df = pd.DataFrame(rows)
    df["diff"] = df[f"f1_{names[1]}"] - df[f"f1_{names[0]}"]
    return df.sort_values("diff").round(3)


def disagreements(A, s, task, bert, llm):
    g = A.gold[s]
    df = pd.DataFrame({"sample_id": g["sample_id"], "title": g["clean_title"], "gold": g[task],
                       "bert": bert, "llm": llm, "bert_max_prob": A.probs[(task, s)].max(1).round(3)})
    df["outcome"] = np.select([(df.bert == df.gold) & (df.llm != df.gold), (df.bert != df.gold) & (df.llm == df.gold),
                               (df.bert == df.gold) & (df.llm == df.gold)], ["bert_only_correct", "llm_only_correct", "both_correct"], "both_wrong")
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--save-dir", default="stage2_out")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--tune", choices=["macro", "official"], default="macro",
                    help="how thresholds are chosen on validation: per-task macro-F1 (primary) or jointly on the "
                         "official score (sensitivity check)")
    ap.add_argument("--splits", default="val,test", help='e.g. "val" before the final test run')
    ap.add_argument("--llm-st1-dir", default=None,
                    help="use these LLM answers for the two ST1 tasks (e.g. .../st1_out/llm_defs_examples); "
                         "write results to a DIFFERENT --save-dir than the baseline analysis")
    a = ap.parse_args()
    splits = a.splits.split(",")
    assert "val" in splits, "thresholds are tuned on validation, so 'val' is required"
    save = Path(a.save_dir)
    save.mkdir(parents=True, exist_ok=True)
    A = Artifacts(a.out_dir, splits, a.llm_st1_dir)
    if a.llm_st1_dir:
        print(f"NOTE: ST1 LLM answers come from {a.llm_st1_dir}; ST2 LLM answers are the original ones.")

    print("== Hierarchy check (training data) ==")
    for child in PARENT:
        print(f"{child}: {len(A.cat_of[child])} labels, {len(A.ambiguous[child])} map to several categories "
              f"{sorted(A.ambiguous[child])[:5]} (left unconstrained)")

    print("\n== Candidate recall vs. ceiling ==")
    ceil = pd.concat([candidate_ceiling(A, s) for s in splits], ignore_index=True)
    print(ceil.to_string(index=False)); ceil.to_csv(save / "candidate_ceiling.csv", index=False)

    taus, curves = tune_taus(A) if a.tune == "macro" else tune_taus_official(A)
    print(f"\n== Confidence thresholds tuned on VALIDATION (criterion: {a.tune}) ==")
    for t in TASKS:
        print(f"{t:17s} tau={taus[t]:.2f}  LLM share " + "  ".join(f"{s}={llm_share(A, s, taus)[t]:.1%}" for s in splits))
    (save / "taus.json").write_text(json.dumps({"taus": taus, "val_curves": curves}, indent=1))

    for s in splits:
        systems = build_systems(A, s, taus)
        res = bootstrap(A, systems, A.gold[s], B=a.bootstrap)
        res.to_csv(save / f"results_{s}.csv", index=False)
        note = " (thresholds were tuned on this split: optimistic)" if s == "val" else " (thresholds fixed from validation)"
        print(f"\n== Results on {s}{note} ==")
        print(res.to_string(index=False))
        b, l = bert_top1(A, s), llm_only(A, s)
        for t in TASKS:
            d = disagreements(A, s, t, b[t], l[t])
            d.to_csv(save / f"disagreements_{t}_{s}.csv", index=False)
            per_class(A, s, t, b[t], l[t]).to_csv(save / f"per_class_{t}_{s}.csv", index=False)
            print(f"{s}/{t}: " + ", ".join(f"{k}={v}" for k, v in d["outcome"].value_counts().items()))
    print(f"\nSaved to {save.resolve()}")


if __name__ == "__main__":
    main()
