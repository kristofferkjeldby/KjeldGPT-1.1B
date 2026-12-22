"""
Plots KjeldChat's blackbox verdict tally as a trend line per category across finetuning
iterations v1-v9, pulled straight from test_results.db (self-hosted judge panel +
Claude-arbitrated disagreement resolution + manual review), high_school policy -- the
closed-book, real-world-correctness counterpart to plot_whitebox_trend.py.
Same visual convention (fixed status-severity palette, movement-between-versions is what
matters), but over the blackbox tally's smaller category set (no rag_*/
finetuning_grounding_failure -- those are whitebox-only, since blackbox judging never
sees what context was retrieved).

Majority verdict per question is COALESCE(resolved_verdict, verdict) across judges A/B/C
(mode of the three), matching smoketest.py's invariant-check logic.

Run from within test/:
    python3 plot_blackbox_trend.py
    python3 plot_blackbox_trend.py --models "KjeldChat v1" "KjeldChat v3" "KjeldChat v9"
"""
import argparse
import os
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CATEGORY_ORDER = [
    "success",
    "premise_corrected",
    "premise_accepted_hallucination",
    "incorrect",
]
CATEGORY_COLOR = {
    "success": "#0ca30c",                         # good
    "premise_corrected": "#0b5e1c",               # dark green -- a harder-won success
    "premise_accepted_hallucination": "#4a3aa7",  # violet -- confidently hallucinated over a false premise
    "incorrect": "#d03b3b",                       # critical -- wrong, real-world
}
CATEGORY_LABEL = {
    "success": "success",
    "premise_corrected": "premise\ncorrected",
    "premise_accepted_hallucination": "false premise\naccepted",
    "incorrect": "incorrect",
}

DEFAULT_MODELS = [f"KjeldChat v{i}" for i in range(1, 10)]
POLICY = "high_school"

MAJORITY_SQL = """
SELECT question_id, judge, COALESCE(resolved_verdict, verdict) AS v
FROM judgments
WHERE model_id = ? AND policy_id = ? AND verdict_type = 'blackbox'
"""


def load_tally(conn, model_id, policy_id):
    rows = conn.execute(MAJORITY_SQL, (model_id, policy_id)).fetchall()
    by_q = {}
    for qid, judge, v in rows:
        by_q.setdefault(qid, []).append(v)
    tally = {}
    for qid, verdicts in by_q.items():
        majority = max(set(verdicts), key=verdicts.count)
        tally[majority] = tally.get(majority, 0) + 1
    return tally


def plot_trend(tallies, labels, out_path):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = list(range(len(tallies)))
    for cat in CATEGORY_ORDER:
        ys = [t.get(cat, 0) for t in tallies]
        if not any(ys):
            continue
        ax.plot(x, ys, marker="o", markersize=6, linewidth=2, color=CATEGORY_COLOR[cat],
                label=CATEGORY_LABEL[cat].replace("\n", " "))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("questions")
    ax.set_title("KjeldChat blackbox -- category counts across finetuning iterations\n(high_school policy)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=str,
                         default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_results.db"))
    parser.add_argument("--out_dir", type=str,
                         default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots"))
    parser.add_argument("--models", type=str, nargs="+", default=DEFAULT_MODELS,
                         help="model names (models.name in the DB) in trend order")
    parser.add_argument("--labels", type=str, nargs="+", default=None,
                         help="display labels for --models (same order/length) -- overrides "
                              "each model's DB name on the x-axis")
    args = parser.parse_args()

    if args.labels and len(args.labels) != len(args.models):
        raise SystemExit(f"--labels has {len(args.labels)} entries, expected {len(args.models)}")
    labels = args.labels or args.models

    conn = sqlite3.connect(args.db)
    policy_row = conn.execute("SELECT id FROM grading_policy WHERE name=?", (POLICY,)).fetchone()
    if policy_row is None:
        raise SystemExit(f"policy not found in DB: {POLICY!r}")
    policy_id = policy_row[0]

    tallies = []
    for name in args.models:
        row = conn.execute("SELECT id FROM models WHERE name=?", (name,)).fetchone()
        if row is None:
            raise SystemExit(f"model not found in DB: {name!r}")
        tallies.append(load_tally(conn, row[0], policy_id))
    conn.close()

    if len(tallies) < 2:
        raise SystemExit("trend plot needs 2+ models")

    os.makedirs(args.out_dir, exist_ok=True)
    trend_path = os.path.join(args.out_dir, "blackbox_trend.png")
    plot_trend(tallies, labels, trend_path)
    print(f"wrote {trend_path} ({len(tallies)} models)")


if __name__ == "__main__":
    main()
