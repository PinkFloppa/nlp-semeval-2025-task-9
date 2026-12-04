import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

TASKS = ["hazard-category", "product-category"]
CODES = {
    "UNINFO": "Title/text do not contain enough information to decide (e.g. title is just a product name or 'archives').",
    "NOISE": "The gold label looks inconsistent or arguably wrong, or two labels are about equally defensible.",
    "MULTI": "The text supports more than one label (several hazards or several kinds of product).",
    "CONV": "The gold label follows a dataset convention that common sense would not predict (e.g. how this kind of recall is usually categorised by the annotators).",
    "MODEL": "The text clearly supports the gold label and the wrong system(s) simply missed or misread it.",
    "OTHER": "None of the above (explain in `note`).",
}
ORDER = ["UNINFO", "NOISE", "MULTI", "CONV", "MODEL", "OTHER"]


def write_taxonomy(path):
    lines = ["# Error taxonomy (fixed before annotating)\n",
             "Pick ONE code per row. If several apply, use the first one in this decision order: "
             + " > ".join(ORDER) + ".\n"]
    lines += [f"- **{c}**: {CODES[c]}" for c in ORDER]
    lines.append("\nAnnotate independently. Do not look at the other annotator's file. Judge from the title/text and the "
                 "gold label, not from which system was right.")
    path.write_text("\n".join(lines), encoding="utf-8")


def cmd_sample(a):
    save = Path(a.save_dir)
    save.mkdir(parents=True, exist_ok=True)
    text = pd.read_parquet(Path(a.out_dir) / "01_clean" / "valid.parquet")[["sample_id", "clean_text"]]
    parts = []
    for t in TASKS:
        d = pd.read_csv(Path(a.stage2_dir) / f"disagreements_{t}_val.csv").fillna("")
        for outcome in ("bert_only_correct", "llm_only_correct", "both_wrong"):
            g = d[d["outcome"] == outcome]
            take = g.sample(min(a.n, len(g)), random_state=a.seed)
            parts.append(take.assign(task=t))
    df = pd.concat(parts, ignore_index=True).merge(text, on="sample_id", how="left")
    df = df.sample(frac=1, random_state=a.seed).reset_index(drop=True)
    df.insert(0, "row_id", np.arange(1, len(df) + 1))
    df["text_snippet"] = df["clean_text"].fillna("").str.slice(0, 600)
    sheet = df[["row_id", "task", "title", "text_snippet", "gold", "bert", "llm"]].assign(category="", note="")
    sheet.to_csv(save / "annotation_sheet.csv", index=False)
    df[["row_id", "sample_id", "task", "outcome", "bert_max_prob"]].to_csv(save / "annotation_key.csv", index=False)
    write_taxonomy(save / "taxonomy.md")
    print(f"{len(df)} rows written to {save}/annotation_sheet.csv")
    print(df.groupby(["task", "outcome"]).size().to_string())


def load_ann(path):
    d = pd.read_csv(path).fillna("")
    d["category"] = d["category"].astype(str).str.strip().str.upper()
    bad = d[~d["category"].isin(CODES)]
    if len(bad):
        raise SystemExit(f"{path}: rows with missing/unknown category: {bad['row_id'].tolist()[:15]} "
                         f"(allowed: {', '.join(CODES)})")
    return d.set_index("row_id")["category"]


def cmd_agree(a):
    save = Path(a.save_dir)
    A, B = load_ann(a.a), load_ann(a.b)
    ids = sorted(set(A.index) & set(B.index))
    A, B = A.loc[ids], B.loc[ids]
    kappa = cohen_kappa_score(A, B)
    print(f"rows: {len(ids)}   raw agreement: {np.mean(A.values == B.values):.1%}   Cohen's kappa: {kappa:.3f}")
    print("\nannotator A (rows) vs annotator B (columns):")
    print(pd.crosstab(A.rename("A"), B.rename("B")).to_string())
    diff = [i for i in ids if A[i] != B[i]]
    sheet = pd.read_csv(save / "annotation_sheet.csv").set_index("row_id")
    tmpl = pd.DataFrame({"row_id": ids, "A": A.values, "B": B.values, "final": ""})
    tmpl["final"] = np.where(tmpl["A"] == tmpl["B"], tmpl["A"], "")
    tmpl["title"] = sheet.loc[ids, "title"].values
    tmpl.to_csv(save / "consensus_template.csv", index=False)
    print(f"\n{len(diff)} rows to discuss; fill `final` for them in {save}/consensus_template.csv")
    if not a.final:
        return
    fin = pd.read_csv(a.final).fillna("")
    fin["final"] = fin["final"].astype(str).str.strip().str.upper()
    if not fin["final"].isin(CODES).all():
        raise SystemExit("consensus file still has empty/unknown `final` cells")
    key = pd.read_csv(save / "annotation_key.csv").merge(fin[["row_id", "final"]], on="row_id")
    by_outcome = pd.crosstab(key["final"], key["outcome"], margins=True)
    by_task = pd.crosstab(key["final"], key["task"], margins=True)
    print("\n== category by outcome ==\n" + by_outcome.to_string())
    print("\n== category by task ==\n" + by_task.to_string())
    pd.concat({"by_outcome": by_outcome, "by_task": by_task}, axis=1).to_csv(save / "error_summary.csv")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--out-dir", required=True, help="main.ipynb outputs folder (for the texts)")
    p.add_argument("--stage2-dir", required=True, help="folder with disagreements_*_val.csv from stage2_analysis.py")
    p.add_argument("--save-dir", default="error_analysis")
    p.add_argument("--n", type=int, default=20, help="max rows per task and outcome")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(fn=cmd_sample)
    p = sub.add_parser("agree")
    p.add_argument("--save-dir", default="error_analysis")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--final", default=None)
    p.set_defaults(fn=cmd_agree)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()