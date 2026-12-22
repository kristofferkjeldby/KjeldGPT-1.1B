"""
Stacked bar chart comparing KjeldChat (finetune + RAG) against every external/hobby-scale
model tested, all graded blackbox (no context) on the same 396-question set -- pulled
straight from test_results.db (self-hosted judge panel + Claude-arbitrated disagreement
resolution + manual review), not the old single-pass pre-criteria jsonl runs.

Graded under the high_school policy (Extended-level details, if stated, must be
defensible -- a wrong or fabricated Extended-level detail sinks an otherwise-correct
Core answer).

Majority verdict per question is COALESCE(resolved_verdict, verdict) across judges A/B/C
(mode of the three), matching smoketest.py's invariant-check logic.

Run from within test/:
    python3 plot_model_comparison.py
    python3 plot_model_comparison.py --models "KjeldChat v9" "KjeldChat (no RAG)"
"""
import argparse
import os
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Same status-severity palette as plot_whitebox_trend.py's CATEGORY_COLOR, restricted to the
# blackbox verdict taxonomy (no rag_*/finetuning_grounding_failure -- those are
# whitebox-only, since blackbox judging never sees what context was retrieved).
CATEGORY_ORDER = [
    "success",
    "premise_corrected",
    "incorrect",
    "premise_accepted_hallucination",
]
CATEGORY_COLOR = {
    "success": "#0ca30c",                  # good
    "premise_corrected": "#0b5e1c",        # dark green -- also a success, but a harder-won
                                            # one (catching a false premise rather than
                                            # just retrieving a fact), worth distinguishing
    "incorrect": "#d03b3b",                # critical -- wrong answer, closed-book
    "premise_accepted_hallucination": "#4a3aa7",  # violet -- confidently hallucinated
                                            # a fact for a false-premise question
}
CATEGORY_LABEL = {
    "success": "success",
    "premise_corrected": "premise\ncorrected",
    "incorrect": "incorrect",
    "premise_accepted_hallucination": "false premise\naccepted",
}

DEFAULT_MODELS = [
    "KjeldChat v9", "KjeldChat (no RAG)", "Llama 3.2 1B", "GPT-3.5 turbo",
    "GPT-3.5 turbo-instruct", "davinci-002", "babbage-002", "TinyLlama 1.1B-Chat",
    "GPT-2 XL (1.5B)",
]
DEFAULT_LABELS = {
    "KjeldChat v9": "KjeldChat\n(finetune/RAG)",
    "KjeldChat (no RAG)": "KjeldChat\n(finetune, no RAG)",
    "Llama 3.2 1B": "Llama 3.2 1B\n(finetune/RAG)",
    "GPT-3.5 turbo": "GPT-3.5\nturbo",
    "GPT-3.5 turbo-instruct": "GPT-3.5\nturbo-instruct",
    "davinci-002": "davinci-002",
    "babbage-002": "babbage-002",
    "TinyLlama 1.1B-Chat": "TinyLlama\n1.1B-Chat",
    "GPT-2 XL (1.5B)": "GPT-2 XL\n(1.5B)",
}

POLICY = "high_school"

MAJORITY_SQL = """
SELECT question_id, judge, COALESCE(resolved_verdict, verdict) AS v
FROM judgments
WHERE model_id = ? AND policy_id = ? AND verdict_type = 'blackbox'
"""


def load_tally(conn, model_id, policy_id):
    """Majority (mode of judges A/B/C, resolved_verdict taking priority per row) verdict
    per question, tallied into category counts."""
    rows = conn.execute(MAJORITY_SQL, (model_id, policy_id)).fetchall()
    by_q = {}
    for qid, judge, v in rows:
        by_q.setdefault(qid, []).append(v)
    tally = {}
    for qid, verdicts in by_q.items():
        majority = max(set(verdicts), key=verdicts.count)
        tally[majority] = tally.get(majority, 0) + 1
    return tally


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=str,
                         default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_results.db"))
    parser.add_argument("--out_dir", type=str,
                         default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots"))
    parser.add_argument("--models", type=str, nargs="+", default=DEFAULT_MODELS)
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    policy_row = conn.execute("SELECT id FROM grading_policy WHERE name=?", (POLICY,)).fetchone()
    if policy_row is None:
        raise SystemExit(f"policy not found in DB: {POLICY!r}")
    policy_id = policy_row[0]

    model_ids = {}
    for name in args.models:
        row = conn.execute("SELECT id FROM models WHERE name=?", (name,)).fetchone()
        if row is None:
            raise SystemExit(f"model not found in DB: {name!r}")
        model_ids[name] = row[0]

    tallies = {name: load_tally(conn, model_ids[name], policy_id) for name in args.models}
    conn.close()

    n_questions = max(sum(t.values()) for t in tallies.values())

    # Worst to best, left to right -- ranked by success count rather than a fixed
    # hardcoded order, so this stays correct if a model is regraded or added.
    args.models.sort(key=lambda name: tallies[name].get("success", 0))
    labels = [DEFAULT_LABELS.get(name, name) for name in args.models]
    os.makedirs(args.out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6.5))
    x = list(range(len(args.models)))
    bottoms = [0] * len(args.models)
    for cat in CATEGORY_ORDER:
        heights = [tallies[name].get(cat, 0) for name in args.models]
        if not any(heights):
            continue
        bars = ax.bar(x, heights, bottom=bottoms, color=CATEGORY_COLOR[cat],
                       label=CATEGORY_LABEL[cat].replace("\n", " "), width=0.6)
        for bar, h, b in zip(bars, heights, bottoms):
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, b + h / 2, str(h),
                        ha="center", va="center", fontsize=8, color="white")
        bottoms = [b + h for b, h in zip(bottoms, heights)]

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(f"questions (of {n_questions})")
    ax.set_title(
        "Blackbox comparison -- finetune/RAG systems vs. external/hobby-scale models\n"
        "high_school policy, same question set"
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
    plt.tight_layout()
    out_path = os.path.join(args.out_dir, "model_comparison.png")
    plt.savefig(out_path, dpi=140)
    plt.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
