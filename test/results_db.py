"""
Shared access to test_results.db for the scripts that generate answers (qa_loop.py,
qa_loop_external.py) and the tools that read verdicts back out
(diagnose_rag_precision.py, finetune/data/generate_grounding_qa.py).

The DB is the single source of truth for the test suite: the `questions` table holds
the 396 scored questions with their grading criteria, `answers` holds one answer per
(question, model), and `judgments` holds the verdicts grade_judgments.py writes. The
generation scripts only ever write `answers` -- judging is a separate step:

    python3 qa_loop.py --model_name "KjeldChat v10"          # generate answers
    python3 grade_judgments.py --model_name "KjeldChat v10" --verdict_type whitebox
    python3 grade_judgments.py --model_name "KjeldChat v10" --verdict_type blackbox
    python3 resolve_disagreements.py ...                     # settle judge splits
    python3 smoketest.py                                     # invariant checks

See METHODOLOGY.md for the grading pipeline itself.
"""
import os
import sqlite3
from collections import Counter

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_results.db")


def connect(path=DB_PATH):
    if not os.path.exists(path):
        raise SystemExit(f"results DB not found: {path}")
    return sqlite3.connect(path, timeout=30)


def load_questions(conn, limit=None):
    """[(question_id, question, type), ...] in id order -- every scored question."""
    rows = conn.execute("SELECT id, question, type FROM questions ORDER BY id").fetchall()
    return rows[:limit] if limit else rows


def prepare_model(conn, name, has_rag, has_trailing_garbage=False, overwrite=False):
    """Returns (model_id, already_answered_question_ids) for a generation run.

    Creates the models row if it doesn't exist. If it does, its flags must match this
    run's -- a name always refers to one configuration. Without overwrite, a rerun
    resumes: questions already answered are skipped, so an interrupted generation run
    loses nothing. With overwrite, the model's existing answers and judgments are
    deleted first (judgments of answers that no longer exist would be meaningless)."""
    row = conn.execute("SELECT id, has_rag, has_trailing_garbage FROM models WHERE name = ?",
                       (name,)).fetchone()
    if row is None:
        cur = conn.execute(
            "INSERT INTO models (name, has_rag, has_trailing_garbage) VALUES (?, ?, ?)",
            (name, int(has_rag), int(has_trailing_garbage)))
        conn.commit()
        return cur.lastrowid, set()

    model_id, db_has_rag, db_garbage = row
    if (bool(db_has_rag), bool(db_garbage)) != (bool(has_rag), bool(has_trailing_garbage)):
        raise SystemExit(
            f"model {name!r} already exists with has_rag={db_has_rag}, "
            f"has_trailing_garbage={db_garbage}, but this run has has_rag={int(has_rag)}, "
            f"has_trailing_garbage={int(has_trailing_garbage)} -- use a different --model_name")
    if overwrite:
        n_judg = conn.execute("DELETE FROM judgments WHERE model_id = ?", (model_id,)).rowcount
        n_ans = conn.execute("DELETE FROM answers WHERE model_id = ?", (model_id,)).rowcount
        conn.commit()
        print(f"--overwrite: deleted {n_ans} answers and {n_judg} judgments for {name!r}",
              flush=True)
        return model_id, set()
    answered = {qid for (qid,) in conn.execute(
        "SELECT question_id FROM answers WHERE model_id = ?", (model_id,))}
    return model_id, answered


def save_answer(conn, question_id, model_id, answer, context):
    """Writes one answer and commits immediately, so a crash mid-run keeps everything
    generated so far (the next run with the same --model_name resumes from there)."""
    conn.execute("INSERT INTO answers (question_id, model_id, answer, context) VALUES (?, ?, ?, ?)",
                 (question_id, model_id, answer, context))
    conn.commit()


def effective_verdicts(conn, model_name, verdict_type, policy):
    """{question_id: verdict} for one model -- the same reading the plot_*.py scripts
    use: each judge row's COALESCE(resolved_verdict, verdict), then the most common of
    the three judges' values per question."""
    model = conn.execute("SELECT id FROM models WHERE name = ?", (model_name,)).fetchone()
    if model is None:
        raise SystemExit(f"unknown model: {model_name!r}")
    pol = conn.execute("SELECT id FROM grading_policy WHERE name = ?", (policy,)).fetchone()
    if pol is None:
        raise SystemExit(f"unknown policy: {policy!r}")
    by_q = {}
    for qid, v in conn.execute(
            "SELECT question_id, COALESCE(resolved_verdict, verdict) FROM judgments "
            "WHERE model_id = ? AND policy_id = ? AND verdict_type = ?",
            (model[0], pol[0], verdict_type)):
        by_q.setdefault(qid, []).append(v)
    return {qid: Counter(vs).most_common(1)[0][0] for qid, vs in by_q.items()}


def cases_with_verdict(conn, model_name, verdict, verdict_type="whitebox", policy="high_school"):
    """[(question_id, question, answer, context), ...] for every question whose
    effective verdict (see effective_verdicts) for this model is `verdict`."""
    verdicts = effective_verdicts(conn, model_name, verdict_type, policy)
    wanted = sorted(qid for qid, v in verdicts.items() if v == verdict)
    if not wanted:
        return []
    model_id = conn.execute("SELECT id FROM models WHERE name = ?", (model_name,)).fetchone()[0]
    rows = conn.execute(
        f"SELECT q.id, q.question, a.answer, a.context FROM questions q "
        f"JOIN answers a ON a.question_id = q.id AND a.model_id = ? "
        f"WHERE q.id IN ({','.join('?' * len(wanted))}) ORDER BY q.id",
        [model_id] + wanted).fetchall()
    return rows
