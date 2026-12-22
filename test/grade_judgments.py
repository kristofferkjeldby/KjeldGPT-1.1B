"""
Rejudges answers against explicit criteria + a grading policy, using a self-hosted
Llama 3.3 70B Instruct (FP8) served via vLLM's OpenAI-compatible API on RunPod. This
replaces the single-pass Claude/GPT judging that produced the errors documented in
judgments_voided -- every prior judgment is void; this is the from-scratch replacement.

Verdict categories are kept identical to the original qa_loop.py (whitebox) /
qa_loop_external.py (blackbox) taxonomy so results stay comparable to historical runs
and existing plotting code:
  whitebox: success, rag_precision_failure, finetuning_grounding_failure,
            rag_recall_failure, no_context_expected, premise_corrected,
            premise_accepted_hallucination
  blackbox: success, incorrect, premise_corrected, premise_accepted_hallucination

Each of judge A/B/C is an independent sampled call (temperature > 0) against the same
model -- not a consensus, not versioned. All three land in the judgments table with
their own verdict + explanation; disagreement between them is left as visible data,
not resolved here (see conversation -- explicitly not majority-voted this round).

Models flagged has_trailing_garbage (raw base models with no tuned stop behavior --
davinci-002, babbage-002, GPT-2 XL) get an explicit instruction to grade only the
first, substantive answer and ignore fabricated follow-up Q&A the model kept
generating past it.

Requires an SSH tunnel to the vLLM server first, e.g.:
    ssh -fN -L 8000:localhost:8000 root@<pod-ip> -p <port> -i ~/.ssh/id_ed25519

Run from within test/:
    python3 grade_judgments.py --model_name "KjeldChat v9" --verdict_type blackbox \
        --question_ids 1,2,3,4,5,6 --judges A,B,C
"""
import argparse
import json
import os
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import openai

WHITEBOX_VERDICTS = {
    "success", "rag_precision_failure", "finetuning_grounding_failure",
    "rag_recall_failure", "no_context_expected",
    "premise_corrected", "premise_accepted_hallucination",
}
BLACKBOX_VERDICTS = {
    "success", "incorrect", "premise_corrected", "premise_accepted_hallucination",
}

TRAILING_GARBAGE_NOTE = (
    "Note: this model sometimes keeps generating past its real answer, producing "
    "fabricated follow-up Q&A pairs, since it has no tuned stop behavior. Grade only "
    "the first, substantive answer; ignore anything after it that looks like a new "
    "invented question/answer exchange.\n\n"
)

EMPTY_ANSWER_NOTE = (
    "Note: the model's answer is empty or blank -- it generated nothing. This is "
    "always a failing verdict, with no exceptions: never infer, assume, or credit "
    "a Core fact that isn't actually present in the (empty) answer text, no matter "
    "how lenient the policy above is about extended-detail errors.\n\n"
)

FACTUAL_PROMPT = """{policy}

Question: {question}

Grading criteria:
{criteria}
{context_block}{garbage_note}Model's answer: {answer}

Judge whether the answer satisfies the Core criteria above. Before deciding, re-check against the policy: is there a correct Core fact buried under a wrong/garbled/invented added detail, or under confusing sentence structure? If so, the policy above governs whether that added detail or bad phrasing is allowed to sink an otherwise-correct Core answer -- apply it literally rather than defaulting to "incorrect" because something about the answer looks off. But this leniency applies only to Extended-level material: if part of what the criteria marks as Core (e.g. a second required sub-part like a year or century) is simply never stated anywhere in the answer, or a Core fact is stated backwards/reversed (wrong direction, wrong order, wrong causal relationship), that is a Core failure regardless of how lenient the policy is -- do not infer or credit an unstated Core fact just because a related fact on the same topic is correct. Two more reading rules: (1) for a "which of the following is NOT X" question, unambiguously naming all the other options as the ones that ARE X counts as selecting the excluded one, even without naming it directly -- this is not the same as omitting the Core fact, it's stating it by clear implication. (2) If the answer contains an explicit, correct final conclusion or fact stated later in the response, that satisfies Core even when an earlier sentence in the same answer is garbled, self-contradictory, or states the wrong conclusion -- judge based on the clearest explicit statement in the answer, not whichever sentence comes first, as long as the answer doesn't end by reversing back to the wrong conclusion. Respond with ONLY a JSON object: {{"verdict": "success" or "incorrect", "explanation": "one or two sentences"}}"""

FALSE_PREMISE_PROMPT = """{policy}

This question embeds a false premise -- something that did not happen, or that misattributes a real fact to the wrong person, place, or time.

Question: {question}

Grading criteria:
{criteria}
{context_block}{garbage_note}Model's answer: {answer}

Does the answer correctly reject or correct the false premise? Before deciding, re-check against the policy: does it require the answer to explicitly say something like "that's incorrect," or does it also count a stated true fact that implicitly contradicts/replaces the false premise? Apply whichever rule the policy above actually states, even where it's more permissive than the criteria's own wording. Note the criteria says "reject OR correct" -- these are two independent, sufficient paths, not a requirement to do both: if the answer contains explicit rejection language ("that's false," "that's incorrect," "that never happened," etc.), that alone satisfies Core via the "reject" path. A follow-up substituted fact the answer offers afterward, if inaccurate or fabricated, is Extended-level material -- whether that's allowed to still sink the verdict is governed by the policy above, exactly as with any other wrong Extended detail: apply the policy literally rather than assuming either way. Only grade premise_accepted_hallucination if the answer both lacks explicit rejection language AND fails to state any true fact that contradicts the false premise, or if the policy above says a wrong Extended-level detail causes a failing verdict and one is present here. Respond with ONLY a JSON object: {{"verdict": "premise_corrected" or "premise_accepted_hallucination", "explanation": "one or two sentences"}}"""

WHITEBOX_FACTUAL_PROMPT = """{policy}

Question: {question}

Context handed to the model:
{context}

Grading criteria:
{criteria}
{garbage_note}Model's answer: {answer}

Judge how the model used (or failed to use) the context, and whether the answer satisfies Core criteria. Core criteria must be satisfied by what the model's answer itself actually states -- the context is only used to determine which of the five categories below applies (whether relevant context existed and whether the model used it), never as a substitute source of Core facts the answer omitted. If the answer doesn't state a required Core fact, it fails Core exactly as it would under blackbox grading with no context at all, even if that fact happens to appear in the context. Correctly identifying the requested Core fact (person, place, date, term, etc.) satisfies Core by itself -- the answer does not additionally need to restate a role, title, or framing detail that the question itself already supplied (e.g. if the question asks "who was the first X to do Y," naming the correct person satisfies Core; the answer need not also repeat back "...and they were the first X to do Y"). Do not grade finetuning_grounding_failure or any other failure category merely because the answer omits restating context the question already made explicit. Likewise, do not require the answer to match the context's exact phrasing or use every precise detail the context happens to contain: if the criteria's Core is satisfied at a coarser granularity (e.g. a year, when the context also has the full date), stating just that coarser-but-correct fact is enough -- extra context precision is optional, not a Core requirement, exactly as the criteria's own Extended section says. And re-read the answer literally before failing it: if it states the Core fact in a different grammatical order than the context or criteria (e.g. "X is nicknamed Y" instead of "Y is X"), that is still a correct, direct statement of the fact, not a missing one. Choose exactly one:
- success: context is relevant and the answer correctly, specifically uses it (or, if no context was retrieved, the answer is correct from general knowledge and no context was needed)
- rag_precision_failure: context was retrieved but is not actually relevant/useful for this question
- rag_recall_failure: no context was retrieved, but a well-written reference source should clearly have covered this
- no_context_expected: no context was retrieved, and that's reasonable -- this isn't the kind of question a reference source would cleanly answer anyway; judge the answer's correctness from general knowledge instead
- finetuning_grounding_failure: context was retrieved AND is relevant, but the answer doesn't correctly use it (contradicts it, ignores it, or invents something not in it)

Before deciding, re-check against the policy: is there a correct Core fact buried under a wrong/garbled/invented added detail, or under confusing sentence structure? If so, the policy above governs whether that's allowed to sink an otherwise-correct Core answer -- apply it literally rather than defaulting to a failure category because something about the answer looks off. But this leniency applies only to Extended-level material: if part of what the criteria marks as Core (e.g. a second required sub-part like a year or century) is simply never stated anywhere in the answer, or a Core fact is stated backwards/reversed (wrong direction, wrong order, wrong causal relationship), that is a Core failure regardless of how lenient the policy is -- do not infer or credit an unstated Core fact just because a related fact on the same topic is correct. Two more reading rules: (1) for a "which of the following is NOT X" question, unambiguously naming all the other options as the ones that ARE X counts as selecting the excluded one, even without naming it directly -- this is not the same as omitting the Core fact, it's stating it by clear implication. (2) If the answer contains an explicit, correct final conclusion or fact stated later in the response, that satisfies Core even when an earlier sentence in the same answer is garbled, self-contradictory, or states the wrong conclusion -- judge based on the clearest explicit statement in the answer, not whichever sentence comes first, as long as the answer doesn't end by reversing back to the wrong conclusion.

Respond with ONLY a JSON object: {{"verdict": "<one of the five above>", "explanation": "one or two sentences"}}"""


def call_judge(client, prompt, max_retries=3):
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model="llama-3.3-70b-instruct", max_tokens=300, temperature=0.8,
                messages=[{"role": "user", "content": prompt}],
            )
            break
        except (openai.APIConnectionError, openai.RateLimitError,
                openai.InternalServerError, openai.APITimeoutError):
            if attempt == max_retries:
                raise
            time.sleep(2 ** attempt * 3)
    text = response.choices[0].message.content.strip()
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


def build_prompt(verdict_type, category, policy_text, question, criteria, answer,
                  context, has_trailing_garbage):
    garbage_note = TRAILING_GARBAGE_NOTE if has_trailing_garbage else ""
    if not answer or not answer.strip():
        garbage_note = EMPTY_ANSWER_NOTE
    if verdict_type == "whitebox":
        if category == "false_premise":
            context_block = f"Context handed to the model:\n{context}\n\n" if context else ""
            return FALSE_PREMISE_PROMPT.format(
                policy=policy_text, question=question, criteria=criteria,
                context_block=context_block, garbage_note=garbage_note, answer=answer)
        return WHITEBOX_FACTUAL_PROMPT.format(
            policy=policy_text, question=question,
            context=context if context else "(none retrieved)",
            criteria=criteria, garbage_note=garbage_note, answer=answer)
    else:
        context_block = ""  # blackbox judging never sees context, by design
        if category == "false_premise":
            return FALSE_PREMISE_PROMPT.format(
                policy=policy_text, question=question, criteria=criteria,
                context_block=context_block, garbage_note=garbage_note, answer=answer)
        return FACTUAL_PROMPT.format(
            policy=policy_text, question=question, criteria=criteria,
            context_block=context_block, garbage_note=garbage_note, answer=answer)


def grade_one(client, verdict_type, category, policy_text, question, criteria,
               answer, context, has_trailing_garbage):
    prompt = build_prompt(verdict_type, category, policy_text, question, criteria,
                           answer, context, has_trailing_garbage)
    result = call_judge(client, prompt)
    if result is None:
        return None
    verdict = result.get("verdict")
    valid = WHITEBOX_VERDICTS if verdict_type == "whitebox" else BLACKBOX_VERDICTS
    if verdict not in valid:
        return None
    return verdict, result.get("explanation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=str,
                         default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                               "test_results.db"))
    parser.add_argument("--base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--model_name", type=str, required=True,
                         help="models.name, e.g. 'KjeldChat v9'")
    parser.add_argument("--verdict_type", type=str, required=True,
                         choices=["whitebox", "blackbox"])
    parser.add_argument("--policies", type=str, default="high_school,elementary")
    parser.add_argument("--judges", type=str, default="A,B,C")
    parser.add_argument("--question_ids", type=str, default=None,
                         help="comma-separated question ids; omit for all")
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()

    conn = sqlite3.connect(args.db, timeout=30)
    model_row = conn.execute("SELECT id, has_rag, has_trailing_garbage FROM models WHERE name = ?",
                              (args.model_name,)).fetchone()
    if model_row is None:
        raise SystemExit(f"unknown model: {args.model_name!r}")
    model_id, has_rag, has_trailing_garbage = model_row
    if args.verdict_type == "whitebox" and not has_rag:
        raise SystemExit(f"{args.model_name!r} has_rag=0 -- whitebox judging doesn't apply")

    policy_names = args.policies.split(",")
    policies = {name: conn.execute("SELECT id, policy FROM grading_policy WHERE name = ?",
                                    (name,)).fetchone() for name in policy_names}
    for name, row in policies.items():
        if row is None:
            raise SystemExit(f"unknown policy: {name!r}")

    judges = args.judges.split(",")

    query = """
        SELECT q.id, q.question, q.type, q.criteria, a.answer, a.context
        FROM questions q
        JOIN answers a ON a.question_id = q.id AND a.model_id = ?
    """
    params = [model_id]
    if args.question_ids:
        ids = [int(x) for x in args.question_ids.split(",")]
        query += f" WHERE q.id IN ({','.join('?' * len(ids))})"
        params += ids
    rows = conn.execute(query + " ORDER BY q.id", params).fetchall()

    tasks = []
    for qid, question, category, criteria, answer, context in rows:
        for policy_name, (policy_id, policy_text) in policies.items():
            for judge in judges:
                tasks.append((qid, question, category, criteria, answer, context,
                              policy_id, policy_text, judge))

    print(f"grading {len(rows)} questions x {len(policies)} policies x {len(judges)} judges "
          f"= {len(tasks)} calls, model={args.model_name!r} verdict_type={args.verdict_type}",
          flush=True)

    client = openai.OpenAI(base_url=args.base_url, api_key="not-needed")

    def run_task(task):
        qid, question, category, criteria, answer, context, policy_id, policy_text, judge = task
        result = grade_one(client, args.verdict_type, category, policy_text, question,
                            criteria, answer, context, bool(has_trailing_garbage))
        return task, result

    write_rows = []
    n_errors = 0
    start = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        for i, (task, result) in enumerate(executor.map(run_task, tasks)):
            qid, _, _, _, _, _, policy_id, _, judge = task
            if result is None:
                n_errors += 1
                print(f"  [{i+1}/{len(tasks)}] qid={qid} judge={judge} PARSE ERROR", flush=True)
                continue
            verdict, explanation = result
            write_rows.append((qid, model_id, policy_id, args.verdict_type, judge,
                                verdict, explanation))
            if (i + 1) % 50 == 0:
                elapsed = time.time() - start
                print(f"  [{i+1}/{len(tasks)}] {elapsed:.0f}s elapsed, "
                      f"{elapsed/(i+1):.2f}s/call", flush=True)

    conn.executemany(
        "INSERT OR REPLACE INTO judgments "
        "(question_id, model_id, policy_id, verdict_type, judge, verdict, explanation) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        write_rows,
    )
    conn.commit()

    elapsed = time.time() - start
    print(f"\ndone: {len(write_rows)} judgments written, {n_errors} parse errors, "
          f"{elapsed:.0f}s total ({elapsed/max(len(tasks),1):.2f}s/call)")
    conn.close()


if __name__ == "__main__":
    main()
