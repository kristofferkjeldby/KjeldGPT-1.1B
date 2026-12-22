"""
One-off audit: re-checks every whitebox case currently labeled finetuning_grounding_failure
(with non-empty context) against the self-hosted Llama 3.3 70B judge, asking a single direct
question -- does this context actually contain what's needed to answer this specific
question, or is it topically-adjacent-but-wrong (the wrong entity/event/topic retrieved)?

This exists because a cheap keyword-overlap heuristic (used earlier in the same session)
had a real blind spot: it missed cases where a wrong-topic passage happens to share
proper nouns with the question (e.g. a "Berlin Wall" question paired with "Battle of
Berlin" context -- both share "Berlin" and "Fall", but refer to different 1945 vs. 1989
events). Asking the actual judge model for a semantic relevance call catches those.

Deduplicated by (question_id, context text) rather than just question_id, since context
is NOT always shared across model versions for the same question (retrieval varies by
model/run, confirmed by direct inspection). A single relevance verdict for a given
(question, context) pair is applied to every (model, policy) group currently classified
finetuning_grounding_failure that shares that exact context.

Resumable: progress is checkpointed to audit_rag_relevance_state.json after every
decision, since the vLLM tunnel has dropped repeatedly this session -- safe to re-run,
already-decided (question_id, context_hash) pairs are skipped.

Run from within test/ (needs the vLLM tunnel up -- see grade_judgments.py's docstring
for the ssh -L command):
    python3 audit_rag_relevance.py
    python3 audit_rag_relevance.py --dry_run   # print decisions, write nothing
"""
import argparse
import hashlib
import json
import os
import time
from collections import defaultdict

import openai
import sqlite3

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_results.db")
STATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_rag_relevance_state.json")

RELEVANCE_PROMPT = """A question and a passage of retrieved context are given. Does the \
passage actually contain the specific information needed to answer this question -- not \
just topically adjacent or sharing some of the same words/names, but genuinely useful for \
determining the answer? Watch specifically for passages about a different but similarly-named \
event, person, or entity than the one the question is actually asking about.

Question: {question}

Retrieved context:
{context}

Respond with ONLY a JSON object: {{"relevant": true/false, "reason": "one short sentence"}}"""


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_state():
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH) as f:
            return json.load(f)
    return {}


def save_state(state):
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    os.replace(tmp, STATE_PATH)


def context_key(question_id, context):
    h = hashlib.sha1(context.encode("utf-8")).hexdigest()[:12]
    return f"{question_id}:{h}"


def call_judge(client, model, prompt, max_retries=4):
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model, max_tokens=200, temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            break
        except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
            if attempt == max_retries:
                raise
            log(f"  !! connection issue ({e}), retrying in {2**attempt * 5}s...")
            time.sleep(2 ** attempt * 5)
    text = response.choices[0].message.content.strip()
    text = text.strip("`").removeprefix("json").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        import re
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=str, default=DB_PATH)
    parser.add_argument("--base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--model", type=str, default="llama-3.3-70b-instruct")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    conn = sqlite3.connect(args.db, timeout=30)
    client = openai.OpenAI(base_url=args.base_url, api_key="not-needed")

    rows = conn.execute("""
        SELECT j.question_id, j.model_id, j.policy_id, j.judge,
               COALESCE(j.resolved_verdict, j.verdict), q.question, a.context
        FROM judgments j
        JOIN questions q ON q.id = j.question_id
        JOIN answers a ON a.question_id = j.question_id AND a.model_id = j.model_id
        WHERE j.verdict_type = 'whitebox' AND a.context IS NOT NULL AND a.context != ''
    """).fetchall()

    by_group = defaultdict(list)
    meta = {}
    for qid, mid, pid, judge, v, qtext, ctx in rows:
        key = (qid, mid, pid)
        by_group[key].append(v)
        meta[key] = (qtext, ctx)

    targets = [key for key, vs in by_group.items() if max(set(vs), key=vs.count) == "finetuning_grounding_failure"]
    log(f"{len(targets)} finetuning_grounding_failure whitebox groups with non-empty context")

    # dedupe by (question_id, context text) -- same context can back multiple (model, policy) groups
    by_ctx_key = defaultdict(list)
    ctx_text = {}
    qtext_by_qid = {}
    for key in targets:
        qid, mid, pid = key
        qtext, ctx = meta[key]
        ck = context_key(qid, ctx)
        by_ctx_key[ck].append(key)
        ctx_text[ck] = ctx
        qtext_by_qid[qid] = qtext

    log(f"{len(by_ctx_key)} distinct (question, context) pairs to judge")

    state = load_state()
    n_relevant = 0
    n_irrelevant = 0
    n_skipped = 0
    n_errors = 0
    fixed_groups = 0

    for i, (ck, groups) in enumerate(by_ctx_key.items(), 1):
        qid = groups[0][0]
        if ck in state:
            decision = state[ck]
            n_skipped += 1
        else:
            prompt = RELEVANCE_PROMPT.format(question=qtext_by_qid[qid], context=ctx_text[ck])
            result = call_judge(client, args.model, prompt)
            if result is None:
                log(f"  [{i}/{len(by_ctx_key)}] q{qid} ({ck}) PARSE ERROR, skipping")
                n_errors += 1
                continue
            decision = {"relevant": result.get("relevant", True), "reason": result.get("reason", "")}
            state[ck] = decision
            save_state(state)

        if decision["relevant"]:
            n_relevant += 1
        else:
            n_irrelevant += 1
            log(f"  [{i}/{len(by_ctx_key)}] q{qid} NOT RELEVANT ({len(groups)} group(s)): {decision['reason']}")
            if not args.dry_run:
                for gqid, gmid, gpid in groups:
                    conn.execute(
                        "UPDATE judgments SET resolved_verdict=?, resolved_explanation=? "
                        "WHERE question_id=? AND model_id=? AND policy_id=? AND verdict_type='whitebox'",
                        ("rag_precision_failure",
                         f"[audit_rag_relevance.py, Llama judge] {decision['reason']}",
                         gqid, gmid, gpid),
                    )
                fixed_groups += len(groups)

        if i % 25 == 0:
            log(f"  [{i}/{len(by_ctx_key)}] progress: {n_relevant} relevant, {n_irrelevant} not, "
                f"{n_skipped} skipped (cached), {n_errors} errors")

    if not args.dry_run:
        conn.commit()
    conn.close()

    log(f"\ndone: {len(by_ctx_key)} (question, context) pairs judged")
    log(f"  relevant: {n_relevant}")
    log(f"  NOT relevant (fixed to rag_precision_failure): {n_irrelevant} pairs, {fixed_groups} judgment groups")
    log(f"  skipped (already cached from a prior run): {n_skipped}")
    log(f"  parse errors: {n_errors}")
    if args.dry_run:
        log("  (--dry_run: no DB writes made)")


if __name__ == "__main__":
    main()
