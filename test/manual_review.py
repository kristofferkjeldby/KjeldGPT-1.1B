"""
Interactive terminal game: quiz yourself against the blackbox judge verdicts already
settled in the DB. A random (question, model, policy) triple is shown -- question,
policy name, criteria, and the model's answer -- with the model name withheld to avoid
bias. You guess the verdict; if you're wrong, you can flag it for manual review.

Only draws from *settled* groups (all 3 judges agree, or resolve_disagreements /
meta_validate already wrote a resolved_verdict) -- unresolved disagreements aren't a
fair quiz question since there's no single "actual" answer yet.

Run from within test/:
    python3 manual_review.py
    python3 manual_review.py --models KjeldChat Llama   # substring match against model name
Quit any time with 'q'. Flagged items are appended to manual_review_log.txt.
"""
import argparse
import random
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

DB = Path(__file__).parent / "test_results.db"
REVIEW_FILE = Path(__file__).parent / "manual_review_log.txt"

VERDICTS = ["success", "incorrect", "premise_corrected", "premise_accepted_hallucination"]
VERDICT_LABELS = {
    "success": "success",
    "incorrect": "incorrect",
    "premise_corrected": "premise_corrected  (false premise, model rejected/corrected it)",
    "premise_accepted_hallucination": "premise_accepted_hallucination  (false premise, model went along with it)",
}


def load_pool(conn, model_filters=None):
    query = """
        SELECT j.question_id, j.model_id, j.policy_id,
               q.question, q.criteria, gp.name, gp.policy,
               a.answer, m.name,
               j.judge, j.verdict, j.explanation, j.resolved_verdict, j.resolved_explanation
        FROM judgments j
        JOIN questions q ON q.id = j.question_id
        JOIN answers a ON a.question_id = j.question_id AND a.model_id = j.model_id
        JOIN grading_policy gp ON gp.id = j.policy_id
        JOIN models m ON m.id = j.model_id
        WHERE j.verdict_type = 'blackbox'
    """
    params = []
    if model_filters:
        query += " AND (" + " OR ".join("m.name LIKE ?" for _ in model_filters) + ")"
        params += [f"%{f}%" for f in model_filters]
    rows = conn.execute(query, params).fetchall()

    groups = {}
    for (qid, mid, pid, question, criteria, policy_name, policy_text,
         answer, model_name, judge, verdict, explanation,
         resolved_verdict, resolved_explanation) in rows:
        key = (qid, mid, pid)
        g = groups.setdefault(key, {
            "meta": (question, criteria, policy_name, policy_text, answer, model_name),
            "judges": {},
        })
        g["judges"][judge] = (verdict, explanation, resolved_verdict, resolved_explanation)

    pool = []
    for key, g in groups.items():
        judges = g["judges"]
        if len(judges) != 3:
            continue
        resolved = {v[2] for v in judges.values() if v[2] is not None}
        if len(resolved) == 1:
            actual_verdict = next(iter(resolved))
            actual_explanation = next(v[3] for v in judges.values() if v[2] == actual_verdict)
        else:
            raw = {v[0] for v in judges.values()}
            if len(raw) == 1:
                actual_verdict = next(iter(raw))
                actual_explanation = next(v[1] for v in judges.values())
            else:
                continue  # unresolved disagreement, not fair game
        question, criteria, policy_name, policy_text, answer, model_name = g["meta"]
        pool.append({
            "qid": key[0], "model_id": key[1], "policy_id": key[2],
            "question": question, "criteria": criteria,
            "policy_name": policy_name, "policy_text": policy_text,
            "answer": answer, "model_name": model_name,
            "actual_verdict": actual_verdict, "actual_explanation": actual_explanation,
        })
    return pool


def prompt_guess():
    print()
    for i, v in enumerate(VERDICTS, 1):
        print(f"  [{i}] {VERDICT_LABELS[v]}")
    print("  [q] quit")
    while True:
        raw = input("\nYour verdict: ").strip().lower()
        if raw == "q":
            return None
        if raw in ("1", "2", "3", "4"):
            return VERDICTS[int(raw) - 1]
        if raw in VERDICTS:
            return raw
        print("  not a valid option, try again")


def append_review(item, guess):
    with open(REVIEW_FILE, "a") as f:
        f.write(
            f"{datetime.now(timezone.utc).isoformat()}\n"
            f"  Question ID:      {item['qid']}\n"
            f"  Model:            {item['model_name']} (model_id={item['model_id']})\n"
            f"  Policy:           {item['policy_name']} (policy_id={item['policy_id']})\n"
            f"  Judgement:        {item['actual_verdict']}\n"
            f"  Manual judgement: {guess}\n"
            f"  Q: {item['question']}\n"
            f"  Criteria: {item['criteria']}\n"
            f"  Answer: {item['answer']}\n"
            f"  Judge explanation: {item['actual_explanation']}\n\n"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, nargs="+", default=None,
                         help="restrict the pool to models whose name contains any of these "
                              "substrings (e.g. --models KjeldChat Llama). Omit for all models. "
                              "The model name is still withheld during play either way.")
    args = parser.parse_args()

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30)
    pool = load_pool(conn, model_filters=args.models)
    conn.close()
    if not pool:
        print("No settled blackbox judgments found for that model filter.")
        sys.exit(1)

    random.shuffle(pool)
    scope = f" (models matching {args.models})" if args.models else ""
    print(f"{len(pool)} settled blackbox judgments loaded{scope}. Let's go.\n")

    total = 0
    flagged = 0
    idx = 0
    while True:
        if idx >= len(pool):
            random.shuffle(pool)
            idx = 0
        item = pool[idx]
        idx += 1

        print("=" * 78)
        print(f"[{item['policy_name']}]  Q{item['qid']}")
        print(f"Question: {item['question']}")
        print(f"Criteria: {item['criteria']}")
        print(f"\nAnswer:\n{item['answer']}")

        guess = prompt_guess()
        if guess is None:
            break
        total += 1

        if guess == item["actual_verdict"]:
            agreed = total - flagged
            print(f"\n✓ Correct.  (agree with {agreed}/{total}, {100*agreed/total:.0f}%)")
        else:
            print(f"\n✗ Wrong. Actual verdict: {item['actual_verdict']}")
            print(f"  Judge explanation: {item['actual_explanation']}")
            mark = input("  Mark for review? [y/N]: ").strip().lower()
            if mark == "y":
                flagged += 1
                append_review(item, guess)
                print(f"  logged to {REVIEW_FILE.name}")
            agreed = total - flagged
            print(f"  (agree with {agreed}/{total}, {100*agreed/total:.0f}%)")

    agreed = total - flagged
    print(f"\nFinal: agreed with {agreed}/{total}" + (f" ({100*agreed/total:.0f}%)" if total else "")
          + f", {flagged} flagged for review")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nbye")
