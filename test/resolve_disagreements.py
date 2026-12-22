"""
Escalates judge disagreements to Claude as an overjudge. The three self-hosted Llama
3.3 70B judges (A/B/C, see grade_judgments.py) are never reconciled by majority vote --
by design, see the conversation this came out of: disagreement is left as visible data
rather than resolved automatically. This script instead resolves it deliberately: for
every (question, model, policy, verdict_type) group where A/B/C didn't all land on the
same verdict, Claude is shown all three verdicts + explanations (not just the raw
question/answer) and asked to decide which is right, or give its own verdict if none
of them are. That decision is written to resolved_verdict/resolved_explanation on all
three rows in the group -- left NULL wherever A/B/C already agreed, since there's
nothing to resolve.

Only disagreements get sent here deliberately: they should be a minority of cases, and
using Claude only for genuinely contested calls keeps this cheap while still getting
an independent second opinion exactly where the self-hosted judge was unsure (a 3-way
split among 5 whitebox categories has no majority at all, and even a 2-1 blackbox split
means one of the three read the answer differently).

Run from within test/ (needs an ANTHROPIC_API_KEY):
    ANTHROPIC_API_KEY=$(cat ~/.anthropic_key) python3 resolve_disagreements.py
"""
import argparse
import json
import os
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import anthropic

WHITEBOX_VERDICTS = {
    "success", "rag_precision_failure", "finetuning_grounding_failure",
    "rag_recall_failure", "no_context_expected",
    "premise_corrected", "premise_accepted_hallucination",
}
BLACKBOX_VERDICTS = {
    "success", "incorrect", "premise_corrected", "premise_accepted_hallucination",
}

RESOLVE_PROMPT = """Three independent judges graded a model's answer against the criteria below and disagreed. You are the overjudge: decide the correct verdict.

Grading policy:
{policy}

Question: {question}

Grading criteria:
{criteria}
{context_block}Model's answer: {answer}

The three judges' verdicts and reasoning:
Judge A: {verdict_a} -- {explanation_a}
Judge B: {verdict_b} -- {explanation_b}
Judge C: {verdict_c} -- {explanation_c}

Valid verdicts for this question: {valid_verdicts}

Decide which verdict is correct -- it may match one of the three judges, or none of them if all three are wrong. Respond with ONLY a JSON object:
{{"verdict": "<one of the valid verdicts>", "explanation": "one or two sentences on why, referencing where the judges went wrong if applicable"}}"""


def call_claude(client, model, prompt, max_retries=3):
    for attempt in range(max_retries + 1):
        try:
            response = client.messages.create(
                model=model, max_tokens=400, thinking={"type": "disabled"},
                messages=[{"role": "user", "content": prompt}],
            )
            break
        except (anthropic.RateLimitError, anthropic.APIConnectionError,
                anthropic.InternalServerError, anthropic.APITimeoutError):
            if attempt == max_retries:
                raise
            time.sleep(2 ** attempt * 5)
    text = next(b.text for b in response.content if b.type == "text").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return None


def resolve_one(client, model, group):
    (question, criteria, answer, context, policy_text, verdict_type,
     verdicts_by_judge) = group
    valid = WHITEBOX_VERDICTS if verdict_type == "whitebox" else BLACKBOX_VERDICTS
    context_block = f"Context handed to the model:\n{context}\n\n" if (verdict_type == "whitebox" and context) else ""
    prompt = RESOLVE_PROMPT.format(
        policy=policy_text, question=question, criteria=criteria,
        context_block=context_block, answer=answer,
        verdict_a=verdicts_by_judge["A"][0], explanation_a=verdicts_by_judge["A"][1],
        verdict_b=verdicts_by_judge["B"][0], explanation_b=verdicts_by_judge["B"][1],
        verdict_c=verdicts_by_judge["C"][0], explanation_c=verdicts_by_judge["C"][1],
        valid_verdicts=", ".join(sorted(valid)),
    )
    result = call_claude(client, model, prompt)
    if result is None or result.get("verdict") not in valid:
        return None
    return result["verdict"], result.get("explanation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=str,
                         default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                               "test_results.db"))
    parser.add_argument("--judge_model", type=str, default="claude-sonnet-5")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--model_name", type=str, default=None,
                         help="restrict to one models.name; omit for all")
    parser.add_argument("--question_ids", type=str, default=None,
                         help="comma-separated question ids; omit for all")
    args = parser.parse_args()

    conn = sqlite3.connect(args.db, timeout=30)
    query = """
        SELECT j.question_id, j.model_id, j.policy_id, j.verdict_type,
               q.question, q.criteria, a.answer, a.context, gp.policy,
               j.judge, j.verdict, j.explanation
        FROM judgments j
        JOIN questions q ON q.id = j.question_id
        JOIN answers a ON a.question_id = j.question_id AND a.model_id = j.model_id
        JOIN grading_policy gp ON gp.id = j.policy_id
    """
    where = []
    params = []
    if args.model_name:
        query += " JOIN models m ON m.id = j.model_id"
        where.append("m.name = ?")
        params.append(args.model_name)
    if args.question_ids:
        ids = [int(x) for x in args.question_ids.split(",")]
        where.append(f"j.question_id IN ({','.join('?' * len(ids))})")
        params += ids
    if where:
        query += " WHERE " + " AND ".join(where)
    rows = conn.execute(query, params).fetchall()

    groups = {}
    for (qid, mid, pid, vtype, question, criteria, answer, context, policy,
         judge, verdict, explanation) in rows:
        key = (qid, mid, pid, vtype)
        groups.setdefault(key, {"meta": (question, criteria, answer, context, policy, vtype),
                                 "judges": {}})
        groups[key]["judges"][judge] = (verdict, explanation)

    disagreements = {k: v for k, v in groups.items()
                      if len(v["judges"]) == 3 and len(set(vv[0] for vv in v["judges"].values())) > 1}
    print(f"{len(groups)} groups total, {len(disagreements)} disagreements to resolve", flush=True)
    if not disagreements:
        conn.close()
        return

    client = anthropic.Anthropic(timeout=120.0)
    keys = list(disagreements.keys())

    def run_one(key):
        g = disagreements[key]
        question, criteria, answer, context, policy, vtype = g["meta"]
        result = resolve_one(client, args.judge_model,
                              (question, criteria, answer, context, policy, vtype, g["judges"]))
        return key, result

    resolved = 0
    n_errors = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        for i, (key, result) in enumerate(executor.map(run_one, keys)):
            qid, mid, pid, vtype = key
            if result is None:
                n_errors += 1
                print(f"  [{i+1}/{len(keys)}] q={qid} m={mid} p={pid} {vtype} PARSE ERROR", flush=True)
                continue
            verdict, explanation = result
            conn.execute(
                "UPDATE judgments SET resolved_verdict = ?, resolved_explanation = ? "
                "WHERE question_id = ? AND model_id = ? AND policy_id = ? AND verdict_type = ?",
                (verdict, explanation, qid, mid, pid, vtype),
            )
            resolved += 1
            if (i + 1) % 25 == 0:
                conn.commit()
                print(f"  [{i+1}/{len(keys)}] ...", flush=True)

    conn.commit()
    print(f"\ndone: {resolved} resolved, {n_errors} parse errors")
    conn.close()


if __name__ == "__main__":
    main()
