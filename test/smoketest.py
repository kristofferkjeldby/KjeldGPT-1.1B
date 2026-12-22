"""
Repeatable invariant checks for test_results.db. Re-run any time after a
grading/regrading pass to catch policy-consistency regressions before they
make it into the article's numbers.

Checks (majority verdict per question/model/policy, using
resolved_verdict where set, else raw verdict; success/premise_corrected
count as "pass", incorrect/premise_accepted_hallucination as "fail"):

  1. Blackbox: every question that passes high_school also passes elementary.
  2. Blackbox: every question that fails elementary also fails high_school.
     (logical contrapositive of #1 -- kept as its own explicit check in case
     verdicts are ever non-binary/malformed and the two diverge.)
  3. Whitebox: every question that passes whitebox (success/premise_corrected,
     not a RAG-process category) also passes blackbox, same policy.
     RAG-failure categories (rag_precision_failure, rag_recall_failure,
     no_context_expected, finetuning_grounding_failure) are a different axis
     from content correctness and are deliberately excluded from this check.

Usage: python3 smoketest.py [--db PATH] [--limit N]
Exit code 0 if all checks pass, 1 if any violations found.
"""
import argparse
import sqlite3
import sys

PASS_VERDICTS = ("success", "premise_corrected")

MAJORITY_SQL = """
WITH eff AS (
    SELECT question_id, model_id, policy_id, verdict_type,
           COALESCE(resolved_verdict, verdict) AS v
    FROM judgments
),
votes AS (
    SELECT question_id, model_id, policy_id, verdict_type,
           SUM(CASE WHEN v IN ({pass_list}) THEN 1 ELSE 0 END) AS pass_votes,
           COUNT(*) AS n
    FROM eff
    GROUP BY question_id, model_id, policy_id, verdict_type
)
SELECT question_id, model_id, policy_id,
       CASE WHEN pass_votes * 2 > n THEN 1 ELSE 0 END AS is_pass
FROM votes
WHERE verdict_type = ?
""".format(pass_list=",".join(f"'{v}'" for v in PASS_VERDICTS))


def load_majorities(conn, verdict_type):
    rows = conn.execute(MAJORITY_SQL, (verdict_type,)).fetchall()
    return {(qid, mid, pid): is_pass for qid, mid, pid, is_pass in rows}


def check(name, violations, limit, describe):
    n = len(violations)
    status = "PASS" if n == 0 else "FAIL"
    print(f"[{status}] {name} -- {n} violation(s)")
    for v in violations[:limit]:
        print(f"    {describe(v)}")
    if n > limit:
        print(f"    ... and {n - limit} more")
    return n == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="test_results.db")
    parser.add_argument("--limit", type=int, default=20,
                         help="max violation rows to print per check")
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    models = dict(conn.execute("SELECT id, name FROM models"))
    questions = dict(conn.execute("SELECT id, question FROM questions"))
    policies = dict(conn.execute("SELECT id, name FROM grading_policy"))
    hs_id = next(pid for pid, name in policies.items() if name == "high_school")
    el_id = next(pid for pid, name in policies.items() if name == "elementary")

    bb = load_majorities(conn, "blackbox")
    wb = load_majorities(conn, "whitebox")

    def label(qid, mid):
        return f"q{qid} [{models[mid]}] \"{questions[qid][:70]}\""

    # 1. blackbox: passes high_school => passes elementary
    v1 = []
    for (qid, mid, pid), is_pass in bb.items():
        if pid == hs_id and is_pass == 1:
            el_pass = bb.get((qid, mid, el_id))
            if el_pass == 0:
                v1.append((qid, mid))
    ok1 = check(
        "Blackbox: high_school pass => elementary pass", v1, args.limit,
        lambda v: f"{label(*v)} -- passes high_school but fails elementary",
    )

    # 2. blackbox: fails elementary => fails high_school
    v2 = []
    for (qid, mid, pid), is_pass in bb.items():
        if pid == el_id and is_pass == 0:
            hs_pass = bb.get((qid, mid, hs_id))
            if hs_pass == 1:
                v2.append((qid, mid))
    ok2 = check(
        "Blackbox: elementary fail => high_school fail", v2, args.limit,
        lambda v: f"{label(*v)} -- fails elementary but passes high_school",
    )

    # 3. whitebox pass => blackbox pass (same policy)
    v3 = []
    for (qid, mid, pid), is_pass in wb.items():
        if is_pass == 1:
            bb_pass = bb.get((qid, mid, pid))
            if bb_pass == 0:
                v3.append((qid, mid, pid))
    ok3 = check(
        "Whitebox pass => blackbox pass (same policy)", v3, args.limit,
        lambda v: f"{label(v[0], v[1])} [{policies[v[2]]}] "
                  f"-- passes whitebox but fails blackbox",
    )

    print()
    all_ok = ok1 and ok2 and ok3
    print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
