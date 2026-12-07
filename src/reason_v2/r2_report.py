"""Markdown report: metrics table of several eval runs (zero-shot, fine-tuned, v1 reference when the split is val) + N fixed example rows side by side with the teacher/note text.
  python r2_report.py --run zeroshot=OUT/eval_test_zeroshot --run ft=OUT/eval_test_ft --out OUT/report_test.md [--v1 v1_samples/v1_val_metrics.json] [--n 20]
Note for readers: val/test ground-truth REASON text is the manifest note (annotator text, often about the crash outcome), not teacher text; only the label fields (hazard, where, action, advice) are the scored targets."""
import argparse, json
from pathlib import Path
import numpy as np
import r2_common as C
K = C.K


def row(name, m):
    g = lambda k, f="acc": m.get(k, {}).get(f, "")
    return [name, m.get("n"), m.get("parse_rate"), g("hazard_all"), g("hazard_events"), m.get("majority_hazard", ""), g("side_known"), g("action_events"), m.get("majority_action", ""), g("advice"),
            m["text"]["distinct_sentences"], m["text"]["distinct_sentence_ratio"], m["text"]["mean_words"], m.get("seconds_per_sample_batched", ""), m.get("ms_per_sample_batch1", "")]


HEAD = ["run", "n", "parse", "hazard (all)", "hazard (events)", "majority hazard", "side", "action (events)", "majority action", "advice", "distinct sentences", "distinct ratio", "mean words", "s/sample batched", "ms/sample batch1"]


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--run", action="append", required=True); ap.add_argument("--out", required=True); ap.add_argument("--v1", default=None); ap.add_argument("--n", type=int, default=20); ap.add_argument("--title", default="Reasoning v2")
    a = ap.parse_args(argv); runs = {}
    for r in a.run: n, d = r.split("=", 1); runs[n] = (json.loads((Path(d) / "metrics.json").read_text()), K.read_jsonl(Path(d) / "generations.jsonl"))
    split = next(iter(runs.values()))[0]["split"]
    L = [f"# {a.title}: {split} report", "", "Accuracy columns are fractions; an unparsed answer counts as wrong. `hazard (all)` includes the calm `none` windows; `hazard (events)` is the v1 headline vs its majority baseline (class `car`).", "",
         "| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)]
    for n, (m, _) in runs.items(): L.append("| " + " | ".join(str(x) for x in row(n, m)) + " |")
    if a.v1 and split == "val":
        v1 = json.loads(Path(a.v1).read_text())
        for tag, key in (("v1 (heat on)", "heat_on"), ("v1 (heat off)", "heat_off")):
            if v1.get(key): L.append("| " + " | ".join(str(x) for x in row(tag, v1[key])) + " |")
    L += ["", "**v1 comparison is on VN val only: v1 was never run on test" + ("; no v1 rows in this table." if split != "val" else ".") + "**"]
    ids = list(runs.values())[0][1]; pick = np.random.default_rng(0).permutation(len(ids))[: a.n]
    L += ["", f"## {a.n} examples (fixed seed, same rows for every run)", ""]
    for i in pick:
        g0 = ids[i]; L += [f"### {g0['id']}  (label: {g0['hazard']} | {g0['where']} | {g0['action']} | {g0['advice']})", f"- last frame: `{g0['last_frame']}`", f"- GT ({g0['reason_source']}): {g0['gt']}"]
        for n, (_, gen) in runs.items(): L.append(f"- {n}: {gen[i]['pred'] or '(empty)'}")
        L.append("")
    Path(a.out).write_text("\n".join(L)); print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
