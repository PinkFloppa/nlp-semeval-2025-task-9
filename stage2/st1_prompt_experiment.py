import argparse
import difflib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

TASKS = ["hazard-category", "product-category"]
SPLIT_FILE = {"val": "valid", "test": "test"}
SEED = 42
QUESTION = {
    "hazard-category": "Which of the following is the category of the food hazard in this report?",
    "product-category": "Which of the following is the category of the food product in this report?",
}


class Ctx:
    def __init__(self, out_dir):
        out = Path(out_dir)
        read = lambda n: pd.read_parquet(out / "01_clean" / f"{n}.parquet").reset_index(drop=True)
        self.out = out
        self.train = read("train")
        self.gold = {s: read(f) for s, f in SPLIT_FILE.items()}
        self.labels = {t: json.loads((out / "03_encoder" / t / "labels.json").read_text()) for t in TASKS}
        self.probs = {(t, s): np.load(out / "03_encoder" / t / f"probs_{s}.npy").astype(np.float32)
                      for t in TASKS for s in SPLIT_FILE}

    def options(self, task, split):
        return [[self.labels[task][i] for i in np.argsort(-row)] for row in self.probs[(task, split)]]

    def bert_top1(self, task, split):
        return [self.labels[task][i] for i in self.probs[(task, split)].argmax(1)]


def cap_words(text, n=600):
    words = list(re.finditer(r"\S+", text))
    return text if len(words) <= n else text[:words[n - 1].end()] + " ..."


def pick_examples(ctx, k):
    ex = {}
    for t in TASKS:
        ex[t] = {}
        for label, grp in ctx.train.groupby(t):
            good = grp[grp["clean_title"].str.split().str.len() >= 6]
            take = good.sample(min(k, len(good)), random_state=SEED)["clean_title"].tolist() if k else []
            ex[t][label] = [x[:160] for x in take]
    return ex


def build_guide(task, labels, defs, examples):
    lines = ["Category guide (these are the conventions of the human annotators of this dataset):"]
    note = (defs.get(task, {}).get("_note") or "").strip()
    if note:
        lines.append(note)
    for l in labels:
        d = (defs.get(task, {}).get(l) or "").strip()
        exs = examples[task].get(l, [])
        if d and d[-1] not in ".!?":
            d += "."
        head = f"- {l}: {d}" if d else f"- {l}"
        if exs:
            head += (" Examples: " if d else ". Examples: ") + "; ".join(f'"{e}"' for e in exs)
        lines.append(head)
    return "\n".join(lines)


def build_prompt(guide, task, title, text, options):
    numbered = "\n".join(f"{i}. {o}" for i, o in enumerate(options, 1))
    return ("You are classifying food recall reports.\n\n"
            f"{guide}\n\n"
            f"Title: {title}\nText: {cap_words(text)}\n\n"
            f"{QUESTION[task]}\n{numbered}\n\n"
            "Answer with exactly one label from the numbered list, copied exactly, and nothing else.")


def _norm(s):
    return re.sub(r"\s+", " ", s.strip().strip("\"'`*.").strip()).lower()


def parse_answer(response, options):
    lines = [l for l in (response or "").splitlines() if l.strip()]
    text = _norm(lines[0]) if lines else ""
    norm_opts = {_norm(o): o for o in options}
    if text in norm_opts:
        return norm_opts[text], "exact"
    m = re.match(r"^(\d+)\s*[.):-]?\s*(.*)$", text)
    if m:
        rest = _norm(m.group(2))
        if rest in norm_opts:
            return norm_opts[rest], "exact"
        if not rest and 1 <= int(m.group(1)) <= len(options):
            return options[int(m.group(1)) - 1], "number"
    close = difflib.get_close_matches(text, list(norm_opts), n=1, cutoff=0.8)
    if close:
        return norm_opts[close[0]], "fuzzy"
    contained = [o for o in norm_opts if o in text]
    if contained:
        return norm_opts[max(contained, key=len)], "contained"
    return options[0], "fallback"


def make_caller(a):
    if a.mock:
        return lambda prompt: "1"
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=Path(a.api_key_file).read_text().strip())
    config = types.GenerateContentConfig(temperature=0, max_output_tokens=256,
                                         thinking_config=types.ThinkingConfig(thinking_level="minimal"))
    return lambda prompt: client.models.generate_content(model=a.model, contents=prompt, config=config).text or ""


def load_jsonl(path):
    if not path.exists():
        return {}
    with open(path) as f:
        return {int(r["sample_id"]): r for r in map(json.loads, f)}


class RateLimiter:
    def __init__(self, rpm):
        self.gap = 60.0 / rpm if rpm else 0.0
        self.lock = threading.Lock()
        self.next = 0.0

    def wait(self):
        if not self.gap:
            return
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next)
            self.next = slot + self.gap
        time.sleep(max(0.0, slot - now))


def retry_wait(msg, attempt):
    m = re.search(r"retry in ([\d.]+)s", msg) or re.search(r"retryDelay'?:\s*'?([\d.]+)s", msg)
    return min(90.0, max(float(m.group(1)) + 1 if m else 0.0, 2.0 ** attempt))


def run_task(ctx, call, guide, task, split, out_dir, limit, workers, limiter, stop):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{task}_{split}.jsonl"
    done = load_jsonl(path)
    part, options = ctx.gold[split], ctx.options(task, split)
    rows = list(zip(part["sample_id"].astype(int), part["clean_title"], part["clean_text"], options))[:limit or None]
    jobs = [(sid, build_prompt(guide, task, ti, te, op), op) for sid, ti, te, op in rows if sid not in done]
    print(f"[{task}] {len(rows) - len(jobs)} already done, {len(jobs)} to run")

    def process(job):
        if stop.is_set():
            return None
        sid, prompt, opts = job
        for attempt in range(10):
            limiter.wait()
            try:
                resp = call(prompt)
                break
            except Exception as e:
                msg = str(e)
                if "PerDay" in msg:
                    stop.set()
                    return None
                wait = retry_wait(msg, attempt)
                print(f"API error ({type(e).__name__}: {' '.join(msg.split())[:80]}...); retry in {wait:.0f}s")
                time.sleep(wait)
        else:
            return None
        pred, method = parse_answer(resp, opts)
        return {"sample_id": sid, "options": opts, "response": resp, "prediction": pred, "method": method}

    with open(path, "a") as f, ThreadPoolExecutor(workers) as ex:
        for rec in ex.map(process, jobs):
            if rec is not None:
                f.write(json.dumps(rec) + "\n")
                f.flush()
    return load_jsonl(path)


def official_score(ht, pt, hp, pp):
    ht, pt, hp, pp = (np.asarray(x) for x in (ht, pt, hp, pp))
    ok = hp == ht
    return (f1_score(ht, hp, average="macro") + (f1_score(pt[ok], pp[ok], average="macro") if ok.any() else 0.0)) / 2


def report(ctx, split, variant, v2_res, save, limit):
    part = ctx.gold[split]
    n = min(limit, len(part)) if limit else len(part)
    ids = part["sample_id"].astype(int).tolist()[:n]
    systems = {t: {"BERT top-1": ctx.bert_top1(t, split)[:n]} for t in TASKS}
    for t in TASKS:
        v1 = load_jsonl(ctx.out / "04_llm" / f"{t}_{split}.jsonl")
        if all(i in v1 for i in ids):
            systems[t]["LLM old prompt"] = [v1[i]["prediction"] for i in ids]
        systems[t][f"LLM {variant}"] = [v2_res[t][i]["prediction"] for i in ids]
        print(f"\n[{t}] parse methods ({variant}): "
              f"{pd.Series([v2_res[t][i]['method'] for i in ids]).value_counts().to_dict()}")
    for t in TASKS:
        gold = part[t].tolist()[:n]
        print(f"\n=== {t} on {split} (n={n}) ===")
        for name, p in systems[t].items():
            print(f"{name:32s} accuracy {np.mean(np.array(p) == np.array(gold)):.4f}   "
                  f"macro-F1 {f1_score(gold, p, average='macro', zero_division=0):.4f}")
        if not limit:
            labels = sorted(set(gold))
            per = pd.DataFrame({k: f1_score(gold, p, labels=labels, average=None, zero_division=0)
                                for k, p in systems[t].items()}, index=labels)
            per.insert(0, "support", pd.Series(gold).value_counts().reindex(labels))
            per.round(3).to_csv(save / f"{variant}_per_class_{t}_{split}.csv")
            print(per.round(3).sort_values("support").to_string())
    if not limit:
        print(f"\n=== ST1 official score on {split} ===")
        for name in systems[TASKS[0]]:
            if all(name in systems[t] for t in TASKS):
                s = official_score(part[TASKS[0]], part[TASKS[1]], systems[TASKS[0]][name], systems[TASKS[1]][name])
                print(f"{name:32s} {s:.4f}")


def cmd_init(a):
    ctx = Ctx(a.out_dir)
    path = Path(a.defs)
    defs = json.loads(path.read_text()) if path.exists() else {}
    for t in TASKS:
        defs.setdefault(t, {})
        defs[t].setdefault("_note", "")
        for l in ctx.labels[t]:
            defs[t].setdefault(l, "")
    path.write_text(json.dumps(defs, indent=1, ensure_ascii=False))
    for t in TASKS:
        print("=" * 30, t)
        for label, grp in ctx.train.groupby(t):
            print(f"\n## {label}  (n={len(grp)})")
            for ti in grp["clean_title"].sample(min(a.show, len(grp)), random_state=SEED):
                print("   -", ti[:140])
    print(f"\nTemplate written to {path}. Fill in ONE short line per label, using TRAIN examples only.")


def cmd_run(a):
    if a.split == "test" and not a.confirm_final:
        raise SystemExit("The test split is for ONE final run with the variant chosen on validation. Add --confirm-final.")
    ctx = Ctx(a.out_dir)
    defs = {} if a.no_defs else json.loads(Path(a.defs).read_text())
    if not a.no_defs and not any(v.strip() for t in TASKS for v in defs.get(t, {}).values()):
        raise SystemExit("No definitions filled in. Fill the JSON file or use --no-defs.")
    examples = pick_examples(ctx, a.examples_per_label)
    guides = {t: build_guide(t, ctx.labels[t], defs, examples) for t in TASKS}
    save = Path(a.save_dir)
    out_dir = save / (f"llm_{a.variant}_pilot" if a.limit else f"llm_{a.variant}")
    (save).mkdir(parents=True, exist_ok=True)
    (save / f"guide_{a.variant}.txt").write_text("\n\n".join(f"### {t}\n{g}" for t, g in guides.items()))
    call = make_caller(a)
    limiter, stop = RateLimiter(a.rpm), threading.Event()
    res = {t: run_task(ctx, call, guides[t], t, a.split, out_dir, a.limit, a.workers, limiter, stop) for t in TASKS}
    n = min(a.limit, len(ctx.gold[a.split])) if a.limit else len(ctx.gold[a.split])
    ids = ctx.gold[a.split]["sample_id"].astype(int).tolist()[:n]
    missing = {t: sum(i not in res[t] for i in ids) for t in TASKS}
    if stop.is_set() or any(missing.values()):
        reason = "Daily API quota reached. " if stop.is_set() else ""
        raise SystemExit(f"{reason}Missing answers: {missing}. Finished answers are saved; run the SAME command again "
                         f"to resume (use --rpm {a.rpm or 12} on the free tier, or enable billing).")
    report(ctx, a.split, a.variant, res, save, a.limit)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--defs", default="st1_definitions.json")
    p.add_argument("--show", type=int, default=8, help="train titles printed per label")
    p.set_defaults(fn=cmd_init)
    p = sub.add_parser("run")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--save-dir", default="st1_prompt_out")
    p.add_argument("--defs", default="st1_definitions.json")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--variant", default="defs_examples")
    p.add_argument("--no-defs", action="store_true")
    p.add_argument("--examples-per-label", type=int, default=2)
    p.add_argument("--limit", type=int, default=0, help="pilot on the first N samples")
    p.add_argument("--confirm-final", action="store_true")
    p.add_argument("--api-key-file", default="api_key.txt")
    p.add_argument("--model", default="gemini-3.5-flash-lite")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--rpm", type=int, default=0,
                   help="max requests per minute over all workers; free tier allows 15 -> use --rpm 12 --workers 4")
    p.add_argument("--mock", action="store_true")
    p.set_defaults(fn=cmd_run)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()