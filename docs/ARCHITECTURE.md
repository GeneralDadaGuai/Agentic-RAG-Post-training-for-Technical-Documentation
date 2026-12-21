# Architecture

Qwen3-8B chooses how to answer a documentation question. The runtime limits which sources the model can read, records the evidence it returns, and checks the final JSON. Post-training teaches the model to use those observations and to recognize when a useful answer requires more information.

## Adaptive protocol v2

The model can answer directly, ask a focused clarification, retrieve locally, consult the web or combine sources. The route is implicit in the conversation. At evaluation time, the policy receives the question and available tool schemas. Private requirements and historical route labels stay outside the prompt.

| Tool | Inputs | Evidence contract |
| --- | --- | --- |
| `search_docs` | Query, optional version and product | Searches the scoped local index and returns chunk IDs with bounded text. |
| `read_document` | Observed chunk ID | Reads a longer preview of a known local result. Guessing an adjacent ID is disallowed. |
| `search_web` | Query and missing evidence | Locates candidates on approved domains. Snippets are navigation aids. |
| `read_web` | URL, optional offset and find string | Returns page text for quotation within the source and fetch limits. |

The general [v2 prompt](../src/techrag/adaptive_protocol.py) allows web-first retrieval or direct reading of a supplied URL. The [GRPO environment](../scripts/agentic_grpo_environment.py) adds a project constraint. The model must observe a local search result before searching the web. Each rollout gets fresh state. The outer loop allows up to eight tool iterations. The [delivery wrapper](../scripts/related_docs_tools_v4.py) limits local searches to two and returns a budget signal after six calls or when prior evidence exceeds 3,400 tokens.

A final response contains exactly three fields. For example, a request about an unspecified private deployment can end with the following clarification.

```json
{
  "answer": "Which server version and transport are you using, and what error did the client report?",
  "abstain": true,
  "citations": []
}
```

Each citation pairs a `chunk_id` with a nonempty verbatim `quote` from previously observed document text. Search summaries cannot substantiate a claim. A missing passage in a truncated preview leaves the rest of the document unresolved.

## Stage 1 · Isolated data and LoRA SFT

The [snapshot encoder](../scripts/prepare_campaign_sft_20261206.py) checks audit completion, duplicate groups, cross-split reviews and unique IDs. It writes split-specific ID lists and encodes only train and dev. The audited snapshot had 1,221 train, 161 dev and 55 test trajectories. The later [benchmark freeze](../scripts/freeze_phase2a_benchmarks.py) separates previously inspected regression questions from the blind cohort, checking IDs and normalized questions. Some evaluations share documentation.

[Encoding checks](../scripts/train_adaptive_sft.py) independently render chat-template prefixes at each message boundary with thinking disabled. Labels start at `-100`. Only assistant emissions after the generation prompt, including tool requests and the final answer, receive token labels. System instructions, user messages, tool observations and padding contribute no loss. Prefix drift, mask disagreement and overlength trajectories fail preparation. The SFT audit recorded 671,805 supervised tokens among 6,081,021 train input tokens with zero truncated rows.

The [trainer](../scripts/train_related_docs_pilot.py) applies LoRA to all linear layers with rank 16, alpha 32 and dropout 0.05. Two epochs at learning rate 5e-5, batch size one and eight accumulation steps produced the step-306 adapter. The context cap was 16,384 tokens.

## Stage 2 · Hybrid retrieval

1. [Resolve scope](../src/techrag/retrieval_v2.py) before selecting candidates. Unknown or ambiguous versions yield actionable feedback. A known alias must resolve to one product and release.
2. Score eligible chunks with BM25 and normalized BGE-M3 vectors in a FAISS inner-product index. Each list contributes up to 24 candidates. Arm A uses the sparse list alone.
3. In Arm B, reciprocal rank fusion sums `1 / (60 + rank)` over lists containing each chunk, with ranks starting at one. Retain the best 24 fused candidates.
4. In Arm C, BGE-Reranker-v2-M3 scores the query and candidate text together. The [bounded retriever](../scripts/related_docs_retriever.py) limits search previews to 550 tokens. Coverage and redundancy influence selection of up to two chunks within 1,200 tokens. The retriever allows 700 tokens on an explicit read before the delivery wrapper applies its limits.

The training index contains 867 chunks with 1,024-dimensional vectors. Its [builder](../scripts/build_grpo_train_hybrid.py) checks overlap with evaluation corpora by identifiers, groups, URLs, products, raw hashes and text. Retrieval ranking and the final evidence budget are measured separately in [Results](RESULTS.md).

## Stage 3 · Reward v3 and multi-turn GRPO

The [frozen reward](../scripts/agentic_grpo_reward_v3.py) separates correctness from tool cost.

1. **Mechanical validation** checks the final JSON, types, observed IDs and exact quotes. A mechanical failure receives zero and bypasses the judge.
2. **Semantic review** checks atomic requirements against the question, observed bodies, tool use and final response. A material error, scope mismatch, unsupported answered requirement or ungrounded claim forces zero. Invalid judge outputs are flagged separately.
3. **Efficiency shaping** applies only to a base reward of 1.00. Deduct 0.03 per repeated same-argument call, 0.01 per call beyond three and 0.01 per bad result after the first. The total deduction is capped at 0.08.

| Outcome | Base reward |
| --- | ---: |
| Complete technical answer, correct clarification or correct direct answer | 1.00 |
| Supported partial response with missing evidence | 0.20 |
| Partial response that missed an answer available in the observations | 0.05 |
| Mechanical or semantic failure | 0.00 |

The final calibration matched 70/70 expected tiers and rejected all 12 known hallucinations. A separate 64-rollout probe tested the loss mask and within-group variation. The [training filter](../scripts/train_agentic_grpo_v3.py) subsequently excluded 17 prompts with conflicting or risky absence claims.

### Native TRL loss masking

Two distributed data parallel ranks each sample four completions for one prompt per step. Both policy and frozen reference adapters start from SFT step 306. The run used TRL 0.29.0, BF16, learning rate 5e-6, eight warm-up steps, cosine decay, KL coefficient 0.02, temperature 0.8 and top-p 0.95. Reward scaling is disabled. Four checkpoints span 160 steps.

TRL supplies the multi-turn `tool_mask`. An [independent check](../scripts/run_grpo_v3_readiness.py) locates assistant spans using EOS boundaries and re-encodes each block of tool responses with its Qwen template. The trainer verifies the effective `tool_mask * completion_mask` after padding and truncation handling. Assistant tokens carry the policy loss. Tool outputs and inserted template tokens contribute zero. An invalid review or mask mismatch quarantines the entire four-sample group and zeros its rewards and loss mask.

## Evaluation boundary

[Dev selection](../scripts/run_grpo_v3_dev_select.py) ranks four GRPO checkpoints against a fixed SFT comparator. [Blind evaluation](../scripts/run_final_blind_ablation_v1.py) freezes rubrics before inference, joins both workers before scoring, and evaluates the selected policy alongside four controls. The judge cannot see the arm name, adapter or reference answer. Paired resampling preserves the correspondence between policies on each question.
