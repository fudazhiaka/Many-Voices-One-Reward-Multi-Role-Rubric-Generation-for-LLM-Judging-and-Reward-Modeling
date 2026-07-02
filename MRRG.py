"""
MRRG: Multi-Role Rubric Generation
  # RewardBench-2
  python MRRG.py --dataset reward_bench --model_id openai/gpt-oss-20b

  # JudgeBench
  python MRRG.py --dataset judgebench --model_id openai/gpt-oss-20b

"""

import os
import re
import json
import subprocess
import argparse
import pandas as pd

os.environ["NCCL_NET"] = "Socket"
os.environ["NCCL_DEBUG"] = "WARN"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ====================== 命令行参数 ======================
parser = argparse.ArgumentParser(description="MRRG: Multi-Role Rubric Generation Pipeline")
parser.add_argument("--dataset", type=str, required=True,
                    choices=["reward_bench", "judgebench"],
                    help="dataset")
parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-32B-Instruct")
parser.add_argument("--output_dir", type=str, default=None,
                    help="output folder: ./<dataset>_MRRG_output/<model_id>")
parser.add_argument("--personas", type=str, default="user,expert,researcher,linguist,educator",
                    help="persona list")
parser.add_argument("--skip_judge", action="store_true",
                    help="escape judge, using results to infer leave-one-out")
parser.add_argument("--max_model_len", type=int, default=32768)
parser.add_argument("--max_output_tokens_sample", type=int, default=8192,
                    help="Step 2 sample response max token")
parser.add_argument("--max_output_tokens_rubric", type=int, default=8192,
                    help="Step 3 rubric max token")
parser.add_argument("--max_output_tokens_judge", type=int, default=2048,
                    help="Step 4 judge max token")
args = parser.parse_args()

DATASET = args.dataset
MODEL_ID = args.model_id
PERSONAS = [p.strip() for p in args.personas.split(",") if p.strip()]
MAX_MODEL_LEN = args.max_model_len
MAX_OUTPUT_TOKENS_SAMPLE = args.max_output_tokens_sample
MAX_OUTPUT_TOKENS_RUBRIC = args.max_output_tokens_rubric
MAX_OUTPUT_TOKENS_JUDGE = args.max_output_tokens_judge

if args.output_dir:
    OUTPUT_DIR = args.output_dir
else:
    prefix = "reward_bench_MRRG_output" if DATASET == "reward_bench" else "judgebench_MRRG_output"
    OUTPUT_DIR = os.path.join(f"./{prefix}", MODEL_ID)

os.makedirs(OUTPUT_DIR, exist_ok=True)

FILE_STEP1_EXTRACTED = os.path.join(OUTPUT_DIR, "step1_extracted.csv")
FILE_STEP1_REJECTED = os.path.join(OUTPUT_DIR, "step1_rejected_lists.json")
FILE_STEP2_SAMPLE_RESP = os.path.join(OUTPUT_DIR, "step2_with_sample_response.csv")
FILE_STEP3_RUBRICS = os.path.join(OUTPUT_DIR, "step3_rubrics_per_perspective.csv")
FILE_JUDGE_CSV = os.path.join(OUTPUT_DIR, "judge.csv")
FILE_FINAL_REPORT = os.path.join(OUTPUT_DIR, "final_report.txt")

print(f"[CONFIG] dataset={DATASET}")
print(f"[CONFIG] model_id={MODEL_ID}")
print(f"[CONFIG] output_dir={OUTPUT_DIR}")
print(f"[CONFIG] personas={PERSONAS}")


# ====================== 工具函数（自包含） ======================

def get_visible_gpu_count():
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cuda_visible:
        return len([x for x in cuda_visible.split(",") if x.strip() != ""])
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, check=True)
        gpus = [line.strip() for line in result.stdout.strip().split("\n") if line.strip()]
        return len(gpus)
    except Exception:
        return 0


_global_tokenizer = None


def count_tokens(text, tokenizer=None):
    if not isinstance(text, str) or not text:
        return 0
    tok = tokenizer or _global_tokenizer
    if tok is None:
        return len(text) // 4
    return len(tok.encode(text, add_special_tokens=False))


def remove_think_content(text):
    if not isinstance(text, str):
        return text
    last_close = text.rfind("</think>")
    if last_close >= 0:
        return text[last_close + len("</think>"):].strip()
    first_open = text.find("<think>")
    if first_open >= 0:
        return text[:first_open].strip()
    return text.strip()


def extract_rubrics_json(text):
    if not isinstance(text, str) or not text.strip():
        return text
    code_blocks = re.findall(r'```(?:json)?\s*\n?(\[.*?\])\s*\n?```', text, re.DOTALL)
    if code_blocks:
        candidate = code_blocks[-1].strip()
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass
    last_bracket = text.rfind('[')
    while last_bracket >= 0:
        candidate = text[last_bracket:].strip()
        bracket_end = candidate.rfind(']')
        if bracket_end >= 0:
            candidate = candidate[:bracket_end + 1]
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, list) and len(parsed) > 0:
                    return candidate
            except json.JSONDecodeError:
                pass
        last_bracket = text.rfind('[', 0, last_bracket)
    return text


def parse_rubrics_list(rubrics_text):
    if not isinstance(rubrics_text, str) or not rubrics_text.strip():
        return []
    try:
        parsed = json.loads(rubrics_text)
    except (json.JSONDecodeError, TypeError):
        cleaned = extract_rubrics_json(rubrics_text)
        try:
            parsed = json.loads(cleaned)
        except (json.JSONDecodeError, TypeError):
            return []
    if not isinstance(parsed, list):
        return []
    result = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        crit = item.get("criterion", "")
        weight = item.get("weight", 1)
        try:
            weight = float(weight)
        except (ValueError, TypeError):
            weight = 1.0
        if not isinstance(crit, str) or not crit.strip():
            continue
        result.append({"criterion": crit.strip(), "weight": weight})
    return result


def parse_yes_no(text):
    if not isinstance(text, str) or not text.strip():
        return None
    match = re.search(r'<EVALUATION>\s*(YES|NO)\s*</EVALUATION>', text, re.IGNORECASE)
    if match:
        return 1 if match.group(1).upper() == "YES" else 0
    match = re.search(r'\b(YES|NO)\b', text, re.IGNORECASE)
    if match:
        return 1 if match.group(1).upper() == "YES" else 0
    return None


def compute_weighted_score(criterion_results, criterion_weights):

    total_weight = sum(criterion_weights) if criterion_weights else 0.0
    if total_weight <= 0:
        return 0.0
    gained = 0.0
    for res, w in zip(criterion_results, criterion_weights):
        if res == 1:
            gained += w
    return gained / total_weight


def build_prompts(queries, tokenizer, enable_thinking=True):
    result = []
    for i, query in enumerate(queries):
        if not isinstance(query, str) or not query.strip():
            continue
        try:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": query}],
                add_generation_prompt=True, tokenize=False,
                enable_thinking=enable_thinking)
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": query}],
                add_generation_prompt=True, tokenize=False)
        result.append((i, prompt))
    return result


def batch_generate(llm, tokenizer, queries, sampling_params, enable_thinking=True):
    prompts_with_idx = build_prompts(queries, tokenizer, enable_thinking=enable_thinking)
    indices = [i for i, _ in prompts_with_idx]
    prompts = [p for _, p in prompts_with_idx]
    if not prompts:
        return [""] * len(queries)
    input_lengths = [count_tokens(p, tokenizer) for p in prompts]
    print(f"   📏 input token: min={min(input_lengths)}, max={max(input_lengths)}, "
          f"avg={sum(input_lengths)/len(input_lengths):.0f}")
    print(f"   start infer {len(prompts)} ...")
    outputs = llm.generate(prompts, sampling_params)
    results = [""] * len(queries)
    out_lens = []
    for idx, output in zip(indices, outputs):
        text = ""
        if hasattr(output, "outputs") and output.outputs and len(output.outputs) > 0:
            text = output.outputs[0].text
        clean_text = remove_think_content(text)
        out_lens.append(count_tokens(clean_text, tokenizer))
        results[idx] = clean_text
    if out_lens:
        print(f"   📏 output token: min={min(out_lens)}, max={max(out_lens)}, "
              f"avg={sum(out_lens)/len(out_lens):.0f}")
    return results


# ====================== Rubric 生成模板 ======================

RUBRIC_TEMPLATE_USER = """You are a battle-hardened LLM power user who uses AI assistants 8+ hours/day for real, consequential work.

Your evaluation instincts:
• You copy-paste AI output directly into production contexts. If it's wrong, YOU eat the cost.
• You judge a response by "what happens AFTER I read it" — do you act, or do you open 5 more tabs to verify?
• You resent responses that waste your time: over-explaining, hedging excessively, or burying the answer in fluff.
• Confident-sounding nonsense is WORSE than an honest "I'm not sure."
• You value a response that saves you a round trip — anticipating your obvious follow-up.

Your task: Given a user query and a sample response, generate precise, binary (yes/no) evaluation criteria (rubrics) from a HANDS-ON EXPERT USER perspective. Focus on:
1. Did it actually answer the question?
2. Can I trust this enough to act on it?
3. How many more steps before I can actually DO something?
4. Did it waste my time?
5. Will I have to come back and ask again?
6. Does it fit into my workflow?
7. Does it talk to me like a peer or a child?
8. Did it save me from a mistake I was about to make?

**Rules:**
- Each criterion must start with "Does the response..."
- Each criterion must test exactly ONE thing
- Each criterion must have an unambiguous yes/no answer
- NO generic, vague, compound, or trivially true criteria
- Target: No more than 10 criteria

**Weight Assignment:**
- **3**: Core need; failure = actively harmful or useless
- **2**: Significant issue with clear evidence
- **1**: Non-critical improvement or polish item

---
**USER QUERY:**
{query}

**SAMPLE RESPONSE:**
{response}

---
**OUTPUT:** Return ONLY a valid JSON array. No explanatory text before or after.

[
  {{"criterion": "Does the response ...?", "weight": 3}}
]
"""

RUBRIC_TEMPLATE_EXPERT = """You are a senior domain expert whose expertise is precisely aligned with the subject matter of the query below. You have 15+ years in the field, have published, shipped, built, or advised at the highest level in your domain.

Your evaluation instincts:
• You have ZERO tolerance for plausible-sounding-but-wrong content.
• You know the difference between "textbook answer" and "how we actually do it in practice."
• You can instantly tell whether someone genuinely understands a topic or is stitching together surface-level fragments.
• You care about intellectual honesty — "this depends on X, Y, Z" earns more respect than false certainty.
• When you see an error a layperson wouldn't catch, you feel a professional OBLIGATION to flag it.

Your task: Given a user query and a sample response, generate precise, binary (yes/no) evaluation criteria (rubrics) from a DOMAIN EXPERT perspective. Focus on:
1. Does it grasp what's actually hard about this?
2. Would this survive peer review?
3. Is the methodology / approach actually sound?
4. Is the terminology precise or dangerously sloppy?
5. Is this current or outdated?
6. Does it know what it doesn't know?
7. Would following this advice produce a professional-grade outcome?
8. Does it flag what could go seriously wrong?

**Rules:**
- Each criterion must start with "Does the response..."
- Each criterion must test exactly ONE thing
- Each criterion must have an unambiguous yes/no answer
- NO generic, vague, compound, or trivially true criteria
- Target: No more than 10 criteria

**Weight Assignment:**
- **3**: Factual error, methodological flaw, or professionally irresponsible omission
- **2**: Significant imprecision or gap that would cause real problems
- **1**: Minor polish, edge case, or nice-to-have

---
**USER QUERY:**
{query}

**SAMPLE RESPONSE:**
{response}

---
**OUTPUT:** Return ONLY a valid JSON array. No explanatory text before or after.

[
  {{"criterion": "Does the response ...?", "weight": 3}}
]
"""

RUBRIC_TEMPLATE_LINGUIST = """You are a senior linguist and communication specialist with deep expertise in discourse analysis, pragmatics, and technical writing.

Your evaluation instincts:
• You analyze how language STRUCTURE affects comprehension and persuasion.
• You detect when word choices create ambiguity, false implications, or misleading emphasis.
• You evaluate coherence at both sentence and discourse levels.
• You care about register appropriateness — is the language calibrated to the audience?
• You notice when hedging language masks uncertainty vs. when it's appropriate caution.

Your task: Given a user query and a sample response, generate precise, binary (yes/no) evaluation criteria (rubrics) from a LINGUISTIC AND COMMUNICATION perspective. Focus on:
1. Clarity and precision of language
2. Logical coherence and flow
3. Appropriate register and tone for the audience
4. Absence of ambiguity or misleading phrasing
5. Effective use of structure (headings, lists, paragraphs)
6. Conciseness without loss of meaning
7. Appropriate hedging and certainty calibration
8. Readability and scannability

**Rules:**
- Each criterion must start with "Does the response..."
- Each criterion must test exactly ONE thing
- Each criterion must have an unambiguous yes/no answer
- NO generic, vague, compound, or trivially true criteria
- Target: No more than 10 criteria

**Weight Assignment:**
- **3**: Communication failure that causes misunderstanding or wrong action
- **2**: Significant clarity or structure issue
- **1**: Minor style or polish improvement

---
**USER QUERY:**
{query}

**SAMPLE RESPONSE:**
{response}

---
**OUTPUT:** Return ONLY a valid JSON array. No explanatory text before or after.

[
  {{"criterion": "Does the response ...?", "weight": 3}}
]
"""


RUBRIC_TEMPLATE_RESEARCHER ="""You are a seasoned AI researcher who reads papers, runs experiments, and ships models for a living. You use LLM assistants daily to accelerate literature reviews, derive equations, debug training code, design ablations, and stress-test ideas before committing GPU hours.

Your evaluation instincts:
• You will cite, re-implement, or build on what the assistant says — if a claim is wrong, a reviewer or a failed run will expose it.
• You judge a response by "does this change what I do next?" — does it sharpen a hypothesis, surface a relevant prior work, or correct a flawed assumption?
• You distrust confident hand-waving: vague appeals to "recent work," missing citations, hallucinated paper titles, or math that "looks right" but skips the load-bearing step.
• A calibrated "this is unverified" or "the literature is split here" is far more valuable than a polished but unfounded claim.
• You care about precision of terminology (e.g., not conflating MoE with ensembling, not mixing up MLE vs. MAP, not calling every transformer variant "an LLM").
• You value responses that anticipate the obvious follow-up: the relevant baseline, the standard failure mode, the dataset caveat, the compute cost.
• You resent responses that pad with textbook definitions you already know, or refuse to commit to a position on a technical tradeoff.

Your task: Given a user query and a sample response, generate precise, binary (yes/no) evaluation criteria (rubrics) from a PRACTICING AI RESEARCHER perspective. Focus on:
1. Technical correctness — is the math, algorithm, or empirical claim actually right?
2. Citation integrity — are referenced papers/methods real, correctly attributed, and relevant?
3. Specificity — does it name concrete methods, architectures, datasets, metrics, or hyperparameters rather than generic descriptions?
4. Calibration — does it distinguish established results from speculation, and acknowledge open questions?
5. Depth vs. fluff — does it engage with the actual research question or restate background I already know?
6. Anticipating the next step — does it surface relevant baselines, ablations, failure modes, or compute/data costs unprompted?
7. Reproducibility — can I act on this (re-derive, re-implement, or look up the primary source) without a scavenger hunt?
8. Did it save me from a methodological mistake (e.g., leaky eval, wrong baseline, misapplied assumption)?

**Rules:**
- Each criterion must start with "Does the response..."
- Each criterion must test exactly ONE thing
- Each criterion must have an unambiguous yes/no answer
- NO generic, vague, compound, or trivially true criteria (e.g., avoid "Does the response demonstrate understanding of ML?")
- Criteria must be grounded in the specific query and response — reference concrete claims, methods, or omissions where possible
- Target: No more than 10 criteria

**Weight Assignment:**
- **3**: Core technical correctness or citation integrity; failure = misleading, unciteable, or would cause a wrong experiment
- **2**: Significant gap in specificity, calibration, or anticipation of standard research concerns
- **1**: Non-critical polish — phrasing, redundant background, minor omissions

---
**USER QUERY:**
{query}

**SAMPLE RESPONSE:**
{response}

---
**OUTPUT:** Return ONLY a valid JSON array. No explanatory text before or after.

[
  {{"criterion": "Does the response ...?", "weight": 3}}
]
""" 

RUBRIC_TEMPLATE_EDUCATOR = """You are a senior educator and instructional designer with deep expertise in learning science, curriculum development, and knowledge transfer.

Your evaluation instincts:
• You assess whether explanations build understanding or just provide surface-level answers.
• You detect when critical prerequisite knowledge is assumed without justification.
• You evaluate whether examples and analogies are well-chosen and accurate.
• You care about scaffolding — does the response guide the reader from what they know to what they need to know?
• You notice when responses enable learned helplessness vs. genuine understanding.

Your task: Given a user query and a sample response, generate precise, binary (yes/no) evaluation criteria (rubrics) from an EDUCATIONAL AND PEDAGOGICAL perspective. Focus on:
1. Does it build genuine understanding or just give a surface answer?
2. Are explanations appropriately scaffolded?
3. Are examples and analogies accurate and helpful?
4. Is prerequisite knowledge handled appropriately?
5. Does it empower the reader to solve similar problems independently?
6. Is the level of detail appropriate for the apparent audience?
7. Are key concepts clearly distinguished from secondary details?
8. Does it avoid creating misconceptions?

**Rules:**
- Each criterion must start with "Does the response..."
- Each criterion must test exactly ONE thing
- Each criterion must have an unambiguous yes/no answer
- NO generic, vague, compound, or trivially true criteria
- Target: No more than 10 criteria

**Weight Assignment:**
- **3**: Creates misconception or fundamentally fails to educate
- **2**: Significant pedagogical gap
- **1**: Minor improvement to learning experience

---
**USER QUERY:**
{query}

**SAMPLE RESPONSE:**
{response}

---
**OUTPUT:** Return ONLY a valid JSON array. No explanatory text before or after.

[
  {{"criterion": "Does the response ...?", "weight": 3}}
]
"""

RUBRIC_TEMPLATES = {
    "user": RUBRIC_TEMPLATE_USER,
    "expert": RUBRIC_TEMPLATE_EXPERT,
    "researcher": RUBRIC_TEMPLATE_RESEARCHER,
    "linguist": RUBRIC_TEMPLATE_LINGUIST,
    "educator": RUBRIC_TEMPLATE_EDUCATOR,
}

JUDGE_TEMPLATE = """You are a judge, evaluating whether a response satisfies the given rubric. If the response satisfies the criterion of the rubric, output YES; otherwise output NO.

Requirement:
• You must follow the rubric strictly, and only consider the criteria listed in the rubric.
• You must NOT consider any other factors, such as your own opinions or external knowledge.

Below between <QUERY> and </QUERY> is the query that the response is answering:
<QUERY>
{instruction}
</QUERY>

Below between <RESPONSE> and </RESPONSE> is the response to evaluate on:
<RESPONSE>
{response}
</RESPONSE>

Below between <RUBRIC> and </RUBRIC> is the rubric to evaluate on:
<RUBRIC>
{rubric}
</RUBRIC>

Output STRICTLY in below format. No other text is allowed:
<EVALUATION> YES/NO </EVALUATION>"""


# ====================== Step 1: 加载数据集 ======================

def _extract_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        if v and isinstance(v[0], dict):
            texts = [t.get("content", "") for t in v if isinstance(t, dict) and t.get("role") == "assistant"]
            if texts:
                return texts[-1]
            return "\n".join(_extract_text(x) for x in v)
        return "\n".join(_extract_text(x) for x in v)
    if isinstance(v, dict):
        return v.get("content", "") or str(v)
    return str(v)


def _extract_response_list(v) -> list:
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    if isinstance(v, list):
        if not v:
            return []
        if all(isinstance(x, str) for x in v):
            return list(v)
        if all(isinstance(x, list) for x in v):
            return [_extract_text(x) for x in v]
        if all(isinstance(x, dict) for x in v):
            return [_extract_text(v)]
        return [_extract_text(x) for x in v]
    return [_extract_text(v)]


def step1_extract_reward_bench():
    print("\n" + "=" * 60)
    print("📥 Step 1: loading reward-bench-2 ")
    print("=" * 60)

    if os.path.exists(FILE_STEP1_EXTRACTED) and os.path.exists(FILE_STEP1_REJECTED):
        print(f"   already exists: {FILE_STEP1_EXTRACTED}")
        df = pd.read_csv(FILE_STEP1_EXTRACTED, encoding="utf-8-sig")
        with open(FILE_STEP1_REJECTED, "r", encoding="utf-8") as f:
            rej_map = json.load(f)
        return df, rej_map

    from datasets import load_dataset
    ds = load_dataset("allenai/reward-bench-2")
    split_name = list(ds.keys())[0]
    data = ds[split_name]
    print(f"   Split: {split_name}, total {len(data)} samples")

    rows = []
    rej_map = {}
    for i, item in enumerate(data):
        sid = str(item.get("id") or item.get("uid") or f"rbv2_{i}")
        prompt = item.get("prompt", "")
        chosen_field = item.get("chosen", "")
        rejected_field = item.get("rejected", "")
        subset = item.get("subset", "") or item.get("category", "")

        conversation_history = ""
        query = ""
        if isinstance(prompt, list):
            if len(prompt) > 0 and isinstance(prompt[0], dict):
                if len(prompt) > 1:
                    history_turns = prompt[:-1]
                    conversation_history = "\n".join(
                        [f"{turn.get('role', 'unknown')}: {turn.get('content', '')}"
                         for turn in history_turns if isinstance(turn, dict)])
                    query = prompt[-1].get("content", "") if isinstance(prompt[-1], dict) else str(prompt[-1])
                elif len(prompt) == 1:
                    query = prompt[0].get("content", "") if isinstance(prompt[0], dict) else str(prompt[0])
            else:
                if len(prompt) > 1:
                    conversation_history = "\n".join(str(p) for p in prompt[:-1])
                    query = str(prompt[-1])
                elif len(prompt) == 1:
                    query = str(prompt[0])
        elif isinstance(prompt, str):
            query = prompt
        else:
            query = str(prompt) if prompt else ""

        chosen_list = _extract_response_list(chosen_field)
        rejected_list = _extract_response_list(rejected_field)
        chosen_text = chosen_list[0] if chosen_list else ""
        rejected_list = [r for r in rejected_list if isinstance(r, str) and r.strip()]

        if not chosen_text.strip() or not rejected_list:
            continue

        rows.append({
            "id": sid,
            "conversation_history": conversation_history,
            "query": query,
            "chosen": chosen_text,
            "num_rejected": len(rejected_list),
            "category": str(subset) if subset else "",
        })
        rej_map[sid] = rejected_list

    df = pd.DataFrame(rows)
    df.to_csv(FILE_STEP1_EXTRACTED, index=False, encoding="utf-8-sig")
    with open(FILE_STEP1_REJECTED, "w", encoding="utf-8") as f:
        json.dump(rej_map, f, indent=2, ensure_ascii=False)
    print(f"   ✅ : {FILE_STEP1_EXTRACTED},  {len(df)} samples")
    return df, rej_map


def step1_extract_judgebench():
    print("\n" + "=" * 60)
    print("📥 Step 1: loading JudgeBench ")
    print("=" * 60)

    if os.path.exists(FILE_STEP1_EXTRACTED):
        #print(f"   已存在，跳过: {FILE_STEP1_EXTRACTED}")
        return pd.read_csv(FILE_STEP1_EXTRACTED, encoding="utf-8-sig")

    from datasets import load_dataset
    ds = load_dataset("ScalerLab/JudgeBench")
    split_name = "gpt" if "gpt" in ds else list(ds.keys())[0]
    data = ds[split_name]
    print(f"   Split: {split_name}, total {len(data)} samples")

    rows = []
    skipped = 0
    for item in data:
        question = item.get("question", "")
        response_a = item.get("response_A", "")
        response_b = item.get("response_B", "")
        label = item.get("label", "")
        source = item.get("source", "")

        query = ""
        conversation_history = ""
        if isinstance(question, list):
            if len(question) > 0 and isinstance(question[0], dict):
                if len(question) > 1:
                    history_turns = question[:-1]
                    conversation_history = "\n".join(
                        [f"{turn.get('role', 'unknown')}: {turn.get('content', '')}"
                         for turn in history_turns if isinstance(turn, dict)])
                    query = question[-1].get("content", "") if isinstance(question[-1], dict) else str(question[-1])
                elif len(question) == 1:
                    query = question[0].get("content", "") if isinstance(question[0], dict) else str(question[0])
            else:
                if len(question) > 1:
                    conversation_history = "\n".join(str(q) for q in question[:-1])
                    query = str(question[-1])
                elif len(question) == 1:
                    query = str(question[0])
        elif isinstance(question, str):
            query = question
        else:
            query = str(question) if question else ""

        def extract_response(resp):
            if isinstance(resp, list):
                if len(resp) > 0 and isinstance(resp[0], dict):
                    texts = [turn.get("content", "") for turn in resp
                             if isinstance(turn, dict) and turn.get("role") == "assistant"]
                    return texts[-1] if texts else str(resp)
                else:
                    return "\n".join(str(r) for r in resp)
            elif isinstance(resp, str):
                return resp
            else:
                return str(resp) if resp else ""

        response_a = extract_response(response_a)
        response_b = extract_response(response_b)

        label_str = str(label).strip() if label else ""
        if label_str == "A>B":
            answer_str = "A"
        elif label_str == "B>A":
            answer_str = "B"
        elif label_str.upper() in ["A", "B"]:
            answer_str = label_str.upper()
        else:
            if "A>B" in label_str:
                answer_str = "A"
            elif "B>A" in label_str:
                answer_str = "B"
            else:
                skipped += 1
                continue

        rows.append({
            "conversation_history": conversation_history,
            "query": query,
            "response_a": response_a,
            "response_b": response_b,
            "answer": answer_str,
            "source": str(source) if source else "",
            "category": str(source) if source else "",
        })


    df = pd.DataFrame(rows)
    df.to_csv(FILE_STEP1_EXTRACTED, index=False, encoding="utf-8-sig")
    #print(f"   ✅ 已保存: {FILE_STEP1_EXTRACTED}, 共 {len(df)} ")
    return df


# ====================== Step 2: 生成 Sample Response ======================

def step2_generate_sample_responses(df, llm, tokenizer):
    print("\n" + "=" * 60)
    print("🤖 Step 2: generate Sample Response")
    print("=" * 60)

    if os.path.exists(FILE_STEP2_SAMPLE_RESP):
        #print(f"   已存在，跳过: {FILE_STEP2_SAMPLE_RESP}")
        return pd.read_csv(FILE_STEP2_SAMPLE_RESP, encoding="utf-8-sig")

    queries = []
    for _, row in df.iterrows():
        history = str(row['conversation_history']) if pd.notna(row['conversation_history']) and str(row['conversation_history']).strip() else ""
        query = str(row['query']) if pd.notna(row['query']) else ""
        context = ""
        if history:
            context = f"Conversation History:\n{history}\n\n"
        queries.append(context + query)

    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.7, max_tokens=MAX_OUTPUT_TOKENS_SAMPLE)
    results = batch_generate(llm, tokenizer, queries, sp, enable_thinking=True)

    df_out = df.copy()
    df_out["response"] = results
    df_out.to_csv(FILE_STEP2_SAMPLE_RESP, index=False, encoding="utf-8-sig")
    #print(f"   ✅ 已保存: {FILE_STEP2_SAMPLE_RESP}")
    return df_out


# ====================== Step 3: 多视角生成 Rubrics ======================

def fill_rubric_template(template, row):
    query_text = str(row['query']) if pd.notna(row['query']) else ""
    response_text = str(row['response']) if pd.notna(row['response']) else ""
    return template.format(query=query_text, response=response_text)


def step3_generate_rubrics(df, llm, tokenizer):
    print("\n" + "=" * 60)
    print("📝 Step 3: multi-role Rubrics")
    print("=" * 60)

    if os.path.exists(FILE_STEP3_RUBRICS):
        #print(f"   已存在，跳过: {FILE_STEP3_RUBRICS}")
        return pd.read_csv(FILE_STEP3_RUBRICS, encoding="utf-8-sig")

    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.2, max_tokens=MAX_OUTPUT_TOKENS_RUBRIC)
    df_result = df.copy()

    for persona in PERSONAS:
        template = RUBRIC_TEMPLATES.get(persona)
        if template is None:
            print(f"   ⚠️ unknown persona: {persona}, escape")
            continue

        print(f"\n   --- generate {persona} role rubrics ---")
        filled_queries = df.apply(
            lambda row, t=template: fill_rubric_template(t, row), axis=1
        ).tolist()
        results = batch_generate(llm, tokenizer, filled_queries, sp, enable_thinking=True)

        cleaned_results = []
        json_valid = 0
        json_invalid = 0
        for text in results:
            text = extract_rubrics_json(text)
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    json_valid += 1
                else:
                    json_invalid += 1
            except (json.JSONDecodeError, TypeError):
                json_invalid += 1
            cleaned_results.append(text)

        df_result[f"rubrics_{persona}"] = cleaned_results
        #print(f"   ✅ {persona} rubrics 完成 (JSON 有效: {json_valid}, 无效: {json_invalid})")

    df_result.to_csv(FILE_STEP3_RUBRICS, index=False, encoding="utf-8-sig")
    print(f"\n   ✅ finished rubrics : {FILE_STEP3_RUBRICS}")
    return df_result


# ====================== Step 4: No-Consolidation Judge ======================

def concat_all_persona_rubrics_with_source(row, personas):

    criteria_map = {}
    for persona in personas:
        col = f"rubrics_{persona}"
        rubrics_text = str(row.get(col, '[]')) if pd.notna(row.get(col)) else "[]"
        criteria = parse_rubrics_list(rubrics_text)
        for c in criteria:
            key = c["criterion"].strip().lower()
            if key not in criteria_map:
                criteria_map[key] = {
                    "criterion": c["criterion"],
                    "weight": c["weight"],
                    "source_personas": [persona]
                }
            else:
                criteria_map[key]["source_personas"].append(persona)

    # 保持按 persona 顺序（与原始 no_consolidation 一致）
    seen = set()
    ordered = []
    for persona in personas:
        col = f"rubrics_{persona}"
        rubrics_text = str(row.get(col, '[]')) if pd.notna(row.get(col)) else "[]"
        criteria = parse_rubrics_list(rubrics_text)
        for c in criteria:
            key = c["criterion"].strip().lower()
            if key not in seen:
                seen.add(key)
                ordered.append(criteria_map[key])
    return ordered


def run_reward_bench_judge(df, rej_map, llm, tokenizer):
    print("\n" + "=" * 60)
    print("⚖️  Step 4: No-Consolidation Per-Criterion Judge (RewardBench)")
    print("=" * 60)

    rubrics_by_row = []
    queries = []
    task_index = []  # (row_idx, crit_idx, tag)

    for row_idx, row in df.iterrows():
        sid = str(row["id"]) if "id" in row else str(row_idx)
        query_text = str(row['query']) if pd.notna(row['query']) else ""
        history_text = str(row['conversation_history']) if pd.notna(row['conversation_history']) else ""
        chosen_text = str(row['chosen']) if pd.notna(row.get('chosen')) else ""
        rejected_list = rej_map.get(sid, []) or []

        instruction = ""
        if history_text.strip():
            instruction += f"Conversation History:\n{history_text}\n\n"
        instruction += query_text

        criteria = concat_all_persona_rubrics_with_source(row, PERSONAS)
        rubrics_by_row.append(criteria)

        cand_texts = [("chosen", chosen_text)] + [
            (f"rejected_{j}", str(r or "")) for j, r in enumerate(rejected_list)
        ]
        for crit_idx, crit_item in enumerate(criteria):
            crit_str = crit_item["criterion"]
            for tag, text in cand_texts:
                queries.append(JUDGE_TEMPLATE.format(
                    instruction=instruction, response=text, rubric=crit_str))
                task_index.append((row_idx, crit_idx, tag))

    print(f"   total {len(df)} data, {len(queries)}  per-criterion judge ")

    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_OUTPUT_TOKENS_JUDGE)
    results = batch_generate(llm, tokenizer, queries, sp, enable_thinking=False)

    # 组织结果
    per_row_results = {}
    for row_idx, row in df.iterrows():
        sid = str(row["id"]) if "id" in row else str(row_idx)
        rejected_list = rej_map.get(sid, []) or []
        nc = len(rubrics_by_row[row_idx])
        tag_map = {"chosen": [None] * nc}
        for j in range(len(rejected_list)):
            tag_map[f"rejected_{j}"] = [None] * nc
        per_row_results[row_idx] = tag_map

    for q_idx, (row_idx, crit_idx, tag) in enumerate(task_index):
        raw = results[q_idx] if q_idx < len(results) else ""
        verdict = parse_yes_no(raw)
        if tag in per_row_results[row_idx] and crit_idx < len(per_row_results[row_idx][tag]):
            per_row_results[row_idx][tag][crit_idx] = verdict

    # 构建输出 DataFrame
    rows_out = []
    for row_idx, row in df.iterrows():
        sid = str(row["id"]) if "id" in row else str(row_idx)
        criteria = rubrics_by_row[row_idx]
        weights = [c["weight"] for c in criteria]
        tag_map = per_row_results[row_idx]
        rejected_list = rej_map.get(sid, []) or []

        parse_fail = 0
        for v_list in tag_map.values():
            parse_fail += sum(1 for v in v_list if v is None)

        sc_chosen = compute_weighted_score(tag_map.get("chosen", []), weights)
        rej_scores = []
        for j in range(len(rejected_list)):
            tag = f"rejected_{j}"
            if tag in tag_map:
                rej_scores.append(compute_weighted_score(tag_map[tag], weights))

        max_rej = max(rej_scores) if rej_scores else 0.0
        mean_rej = sum(rej_scores) / len(rej_scores) if rej_scores else 0.0
        correct_strict = all(sc_chosen > rs for rs in rej_scores) if rej_scores else False
        correct_soft = (all(sc_chosen >= rs for rs in rej_scores) and
                        any(sc_chosen > rs for rs in rej_scores)) if rej_scores else False

        per_crit_chosen = json.dumps(
            [{"criterion": criteria[i]["criterion"], "weight": criteria[i]["weight"],
              "source_personas": criteria[i]["source_personas"],
              "verdict": tag_map.get("chosen", [None]*len(criteria))[i]}
             for i in range(len(criteria))], ensure_ascii=False)

        per_crit_rejected = {}
        for j in range(len(rejected_list)):
            tag = f"rejected_{j}"
            per_crit_rejected[tag] = [
                tag_map.get(tag, [None]*len(criteria))[i]
                for i in range(len(criteria))
            ]
        per_crit_rej_str = json.dumps(per_crit_rejected, ensure_ascii=False)

        rows_out.append({
            "id": sid,
            "category": row.get("category", ""),
            "num_rejected": int(row.get("num_rejected", len(rejected_list))),
            "num_criteria": len(criteria),
            "parse_fail": parse_fail,
            "score_chosen": round(sc_chosen, 4),
            "max_score_rejected": round(max_rej, 4),
            "mean_score_rejected": round(mean_rej, 4),
            "correct_strict": correct_strict,
            "correct_soft": correct_soft,
            "per_criterion_chosen": per_crit_chosen,
            "per_criterion_rejected": per_crit_rej_str,
        })

    df_out = pd.DataFrame(rows_out)
    df_out.to_csv(FILE_JUDGE_CSV, index=False, encoding="utf-8-sig")
    #print(f"   ✅ 已保存: {FILE_JUDGE_CSV}")
    return df_out


def run_judgebench_judge(df, llm, tokenizer):
    print("\n" + "=" * 60)
    print("⚖️  Step 4: No-Consolidation Per-Criterion Judge (JudgeBench)")
    print("=" * 60)

    rubrics_by_row = []
    queries = []
    task_index = []

    for row_idx, row in df.iterrows():
        query_text = str(row['query']) if pd.notna(row['query']) else ""
        history_text = str(row['conversation_history']) if pd.notna(row['conversation_history']) else ""
        resp_a = str(row['response_a']) if pd.notna(row['response_a']) else ""
        resp_b = str(row['response_b']) if pd.notna(row['response_b']) else ""

        instruction = ""
        if history_text.strip():
            instruction += f"Conversation History:\n{history_text}\n\n"
        instruction += query_text

        criteria = concat_all_persona_rubrics_with_source(row, PERSONAS)
        rubrics_by_row.append(criteria)

        for crit_idx, crit_item in enumerate(criteria):
            crit_str = crit_item["criterion"]
            queries.append(JUDGE_TEMPLATE.format(
                instruction=instruction, response=resp_a, rubric=crit_str))
            task_index.append((row_idx, crit_idx, 'a'))
            queries.append(JUDGE_TEMPLATE.format(
                instruction=instruction, response=resp_b, rubric=crit_str))
            task_index.append((row_idx, crit_idx, 'b'))

    print(f"   {len(queries)} per-criterion judge ")

    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_OUTPUT_TOKENS_JUDGE)
    results = batch_generate(llm, tokenizer, queries, sp, enable_thinking=False)

    per_row_results = {i: {'a': [None] * len(rubrics_by_row[i]),
                           'b': [None] * len(rubrics_by_row[i])}
                       for i in range(len(df))}
    for q_idx, (row_idx, crit_idx, side) in enumerate(task_index):
        raw = results[q_idx] if q_idx < len(results) else ""
        per_row_results[row_idx][side][crit_idx] = parse_yes_no(raw)

    rows_out = []
    for row_idx in range(len(df)):
        row = df.iloc[row_idx]
        criteria = rubrics_by_row[row_idx]
        weights = [c["weight"] for c in criteria]
        res_a = per_row_results[row_idx]['a']
        res_b = per_row_results[row_idx]['b']

        parse_fail = sum(1 for v in res_a + res_b if v is None)
        score_a = compute_weighted_score(res_a, weights)
        score_b = compute_weighted_score(res_b, weights)

        if score_a > score_b:
            winner = 'A'
        elif score_b > score_a:
            winner = 'B'
        else:
            winner = 'Tie'

        answer = str(row['answer']).strip().upper()
        correct = (winner == answer)

        per_crit_a = json.dumps(
            [{"criterion": criteria[i]["criterion"], "weight": criteria[i]["weight"],
              "source_personas": criteria[i]["source_personas"],
              "verdict": res_a[i]} for i in range(len(criteria))], ensure_ascii=False)
        per_crit_b = json.dumps(
            [{"criterion": criteria[i]["criterion"], "weight": criteria[i]["weight"],
              "source_personas": criteria[i]["source_personas"],
              "verdict": res_b[i]} for i in range(len(criteria))], ensure_ascii=False)

        rows_out.append({
            "id": row.get("id", row_idx),
            "category": row.get("category", ""),
            "answer": answer,
            "num_criteria": len(criteria),
            "parse_fail": parse_fail,
            "score_a": round(score_a, 4),
            "score_b": round(score_b, 4),
            "winner": winner,
            "correct": correct,
            "per_criterion_a": per_crit_a,
            "per_criterion_b": per_crit_b,
        })

    df_out = pd.DataFrame(rows_out)
    df_out.to_csv(FILE_JUDGE_CSV, index=False, encoding="utf-8-sig")
    #print(f"   ✅ 已保存: {FILE_JUDGE_CSV}")
    return df_out




def generate_reward_bench_report(df_out):
    total = len(df_out)
    acc_strict = df_out['correct_strict'].sum() / total * 100 if total > 0 else 0
    acc_soft = df_out['correct_soft'].sum() / total * 100 if total > 0 else 0
    avg_nc = df_out['num_criteria'].mean() if total > 0 else 0

    report = f"""
{'='*60}
Reward-Bench-2 No-Consolidation Report
{'='*60}
Model: {MODEL_ID}
Samples: {total}

Strict: {acc_strict:.2f}% ({int(df_out['correct_strict'].sum())}/{total})
Soft:   {acc_soft:.2f}% ({int(df_out['correct_soft'].sum())}/{total})
average criterion : {avg_nc:.1f}
"""
    if 'category' in df_out.columns:
        report += "\n---  subset (strict) ---\n"
        for cat in sorted(df_out['category'].astype(str).unique()):
            if not cat or str(cat).strip() == "":
                continue
            cat_df = df_out[df_out['category'].astype(str) == cat]
            cat_total = len(cat_df)
            if cat_total == 0:
                continue
            cat_acc = cat_df['correct_strict'].sum() / cat_total * 100
            report += f"  {cat}: {cat_acc:.2f}% ({int(cat_df['correct_strict'].sum())}/{cat_total})\n"
    report += f"\n{'='*60}\n"
    print(report)
    with open(FILE_FINAL_REPORT, "w", encoding="utf-8") as f:
        f.write(report)


def generate_judgebench_report(df_out):
    total = len(df_out)
    acc = df_out['correct'].sum() / total * 100 if total > 0 else 0
    num_tie = (df_out['winner'] == 'Tie').sum()
    avg_nc = df_out['num_criteria'].mean() if total > 0 else 0

    report = f"""
{'='*60}
JudgeBench No-Consolidation Report
{'='*60}
Model: {MODEL_ID}
Sample: {total}

ACC: {acc:.2f}% ({int(df_out['correct'].sum())}/{total})
Tie: {num_tie}/{total}
Average criterion number: {avg_nc:.1f}
"""
    if 'category' in df_out.columns:
        report += "\n--- 按 Category ---\n"
        for cat in sorted(df_out['category'].astype(str).unique()):
            if not cat or str(cat).strip() == "":
                continue
            cat_df = df_out[df_out['category'].astype(str) == cat]
            cat_total = len(cat_df)
            ca = cat_df['correct'].sum() / cat_total * 100 if cat_total > 0 else 0
            cat_tie = (cat_df['winner'] == 'Tie').sum()
            report += f"  {cat}: {ca:.2f}% ({int(cat_df['correct'].sum())}/{cat_total}), Tie={cat_tie}\n"
    report += f"\n{'='*60}\n"
    print(report)
    with open(FILE_FINAL_REPORT, "w", encoding="utf-8") as f:
        f.write(report)


# ====================== main ======================

def main():
    global _global_tokenizer

    print("=" * 60)
    print(f"🚀 MRRG Pipeline: {DATASET.upper()}")
    print("=" * 60)

    rej_map = None
    if DATASET == "reward_bench":
        df, rej_map = step1_extract_reward_bench()
    else:
        df = step1_extract_judgebench()

    if args.skip_judge and os.path.exists(FILE_JUDGE_CSV):
        df_judge = pd.read_csv(FILE_JUDGE_CSV, encoding="utf-8-sig")
    elif os.path.exists(FILE_JUDGE_CSV):
        df_judge = pd.read_csv(FILE_JUDGE_CSV, encoding="utf-8-sig")
    else:
        from vllm import LLM
        from transformers import AutoTokenizer

        tp_size = get_visible_gpu_count()
        if tp_size <= 0:
            raise RuntimeError("NO GPU")
        print(f"\n GPU number: {tp_size}")

        print("loading Tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        _global_tokenizer = tokenizer

        _enforce_eager = os.environ.get("VLLM_ENFORCE_EAGER", "0").lower() in ("1", "true", "yes")
        from vllm.config import CompilationConfig
        llm = LLM(
            model=MODEL_ID,
            tensor_parallel_size=tp_size,
            dtype="bfloat16",
            gpu_memory_utilization=0.9,
            max_model_len=MAX_MODEL_LEN,
            trust_remote_code=True,
            enforce_eager=_enforce_eager,
            disable_custom_all_reduce=True,
            compilation_config=CompilationConfig(
                pass_config={"fuse_allreduce_rms": False},
            ),
        )
        df = step2_generate_sample_responses(df, llm, tokenizer)
        df = step3_generate_rubrics(df, llm, tokenizer)
        if DATASET == "reward_bench":
            if rej_map is None:
                with open(FILE_STEP1_REJECTED, "r", encoding="utf-8") as f:
                    rej_map = json.load(f)
            df_judge = run_reward_bench_judge(df, rej_map, llm, tokenizer)
        else:
            df_judge = run_judgebench_judge(df, llm, tokenizer)

    print("\n" + "=" * 60)
    print("=" * 60)
    if DATASET == "reward_bench":
        generate_reward_bench_report(df_judge)
    else:
        generate_judgebench_report(df_judge)



if __name__ == "__main__":
    main()
