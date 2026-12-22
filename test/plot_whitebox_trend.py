"""
Plots KjeldChat's whitebox verdict tally as a trend line per category across finetuning
iterations v1-v9, pulled straight from test_results.db (self-hosted judge panel +
Claude-arbitrated disagreement resolution + manual review), high_school policy. What
carries information is the movement between versions, not any single version's tally.

Categories are colored by outcome severity (a fixed status palette, not an arbitrary
categorical one), since they're inherently good/bad states, not unordered identities:
success (good), the two "not a real failure" categories (muted neutral), and the
three failure categories (warning/serious/critical, ordered by how directly each
implicates finetuning vs. retrieval).

Majority verdict per question is COALESCE(resolved_verdict, verdict) across judges A/B/C
(mode of the three), matching smoketest.py's invariant-check logic.

Run from within test/:
    python3 plot_whitebox_trend.py
    python3 plot_whitebox_trend.py --models "KjeldChat v1" "KjeldChat v3" "KjeldChat v9"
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
    "no_context_expected",
    "rag_recall_failure",
    "rag_precision_failure",
    "finetuning_grounding_failure",
    "premise_accepted_hallucination",
]
CATEGORY_COLOR = {
    "success": "#0ca30c",                  # good
    "premise_corrected": "#0b5e1c",        # dark green -- a harder-won success than plain
                                            # correctness (see plot_model_comparison.py)
    "no_context_expected": "#898781",      # muted -- not a failure, question isn't wikipedia-answerable
    "rag_recall_failure": "#fab219",       # warning -- retrieval missed an available passage
    "rag_precision_failure": "#ec835a",    # serious -- retrieved passage wasn't relevant
    "finetuning_grounding_failure": "#d03b3b",  # critical -- relevant context, not used correctly
    "premise_accepted_hallucination": "#4a3aa7",  # violet -- distinct failure mode: confidently
                                            # hallucinated a fact for a question with a false premise,
                                            # not a RAG or ordinary grounding issue
}
CATEGORY_LABEL = {
    "success": "success",
    "premise_corrected": "premise\ncorrected",
    "no_context_expected": "no context\nexpected",
    "rag_recall_failure": "RAG recall\nfailure",
    "rag_precision_failure": "RAG precision\nfailure",
    "finetuning_grounding_failure": "finetuning\ngrounding failure",
    "premise_accepted_hallucination": "false premise\naccepted",
}

DEFAULT_MODELS = [f"KjeldChat v{i}" for i in range(1, 10)]
POLICY = "high_school"

MAJORITY_SQL = """
SELECT question_id, judge, COALESCE(resolved_verdict, verdict) AS v
FROM judgments
WHERE model_id = ? AND policy_id = ? AND verdict_type = 'whitebox'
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
    ax.set_title("KjeldChat whitebox -- category counts across finetuning iterations\n(high_school policy)")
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
        raise SystemExit("trend plot needs 2+ models -- a single model's tally is already "
                          "readable as a one-off query")

    os.makedirs(args.out_dir, exist_ok=True)
    trend_path = os.path.join(args.out_dir, "whitebox_trend.png")
    plot_trend(tallies, labels, trend_path)
    print(f"wrote {trend_path} ({len(tallies)} models)")


if __name__ == "__main__":
    main()
