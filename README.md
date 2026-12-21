# Adaptive Agentic RAG Post-Training for Technical Documentation

This repository trains **Qwen3-8B** to decide when to answer directly, ask for clarification, or gather evidence with four tools. It combines LoRA supervised fine-tuning (SFT), hybrid retrieval and multi-turn Group Relative Policy Optimization (GRPO) with TRL and distributed data parallel training.

**The main finding** is that retrieval quality and final answer quality need separate evaluation. Reranking raised offline Recall@10 from 0.6720 to 0.8414. GRPO improved dev completion from 55.00% to 62.50%, while hybrid SFT had the highest blind completion rate at 40.68%.

[Architecture and reward design](docs/ARCHITECTURE.md) · [Full results and uncertainty](docs/RESULTS.md) · [Offline quick start](#offline-quick-start)

## How it works

```text
1  Data and LoRA SFT
   Split and audit trajectories → supervise assistant turns → Qwen3-8B adapter
                                  |
                                  v
2  Hybrid retrieval
   BM25 + BGE-M3 / FAISS → reciprocal rank fusion → BGE-Reranker-v2-M3
                                  |
                                  v
3  Three-layer anti-hallucination Reward v3 and multi-turn GRPO
   Validate quotes → check claims → apply efficiency penalties
   Update the policy with TRL tool masks and two DDP ranks
```

The agent can call `search_docs`, `read_document`, `search_web` and `read_web`. Citations must quote observed text verbatim. A semantic judge checks whether the answer follows from that evidence, including product and version constraints. Only full-credit responses receive efficiency penalties.

## Audited benchmark results

These tables summarize the original experiments. The [experimental record](docs/RESULTS.md) includes label policies, judge limitations, calibration, readiness, training stability and paired comparisons.

### Offline retrieval

Of 40 dev questions, 31 had local relevance labels. The primary analysis uses cited IDs where possible and observed IDs otherwise.

| Retrieval | Recall@5 | Recall@10 | nDCG@10 | Selected recall |
| --- | ---: | ---: | ---: | ---: |
| A · BM25 | 0.6075 | 0.6720 | 0.5563 | 0.4704 |
| B · BM25 + dense fusion | 0.6425 | 0.7473 | 0.5646 | 0.3495 |
| C · Fusion + reranking | **0.7984** | **0.8414** | **0.6492** | **0.5161** |

### Fixed-weight hybrid A/B

On the same 40 dev questions, a local, unblinded review compared two retrieval settings without retraining the agent. The review method differs from Reward v3.

| Arm | Complete | Mechanical pass | Tool calls | Mean seconds |
| --- | ---: | ---: | ---: | ---: |
| A | 15/40 (37.5%) | 32/40 | 120 | 27.31 |
| C | 19/40 (47.5%) | 36/40 | 112 | 29.84 |

### Cross-domain dev selection

All five checkpoints used Arm C and the frozen v3 judge. Completion includes full technical answers, correct clarifications and correct direct answers.

| Checkpoint | MCP (18) | Sentence Transformers (22) | Complete (40) | Calls | Mean input tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| `sft_306` | 9 | 13 | 22 (55.00%) | 124 | 10,269.3 |
| `grpo_40` | 9 | 13 | 22 (55.00%) | 111 | 9,150.6 |
| `grpo_80` | 8 | 15 | 23 (57.50%) | 112 | 9,055.9 |
| `grpo_120` | 9 | 15 | 24 (60.00%) | 107 | 8,466.1 |
| `grpo_160` | 9 | 16 | **25 (62.50%)** | 109 | 8,563.3 |

### Blind five-arm ablation

The full cohort contains 59 questions. Keeping the first occurrence of each normalized question leaves 56. The last two columns use the full cohort.

| Policy | Complete (59) | Complete (56) | Calls | Mean input tokens |
| --- | ---: | ---: | ---: | ---: |
| Base, single BM25 retrieval | 13 (22.03%) | 13 (23.21%) | 59 | 1,796.7 |
| Base agent, BM25 | 7 (11.86%) | 7 (12.50%) | 190 | 13,741.4 |
| SFT 306, BM25 | 23 (38.98%) | 23 (41.07%) | 131 | 7,175.9 |
| SFT 306, Arm C | **24 (40.68%)** | **24 (42.86%)** | 130 | 7,217.7 |
| GRPO 160, Arm C | 22 (37.29%) | 22 (39.29%) | 115 | 6,134.6 |

On the 59 questions, GRPO solved three questions that hybrid SFT missed and lost five that SFT solved. The paired difference was **−3.39 percentage points** (95% bootstrap CI −11.86 to +6.78). GRPO used fewer tools and input tokens, but the blind comparison leaves its effect on completion uncertain.

## Repository structure

```text
├── configs/             Retrieval, dataset and distributed settings
├── docs/
│   ├── ARCHITECTURE.md  Evidence contracts, masking and rewards
│   └── RESULTS.md       Tables, paired intervals and audit trail
├── examples/pipeline/   Fictional documents and source lists
├── scripts/             SFT, indexing, calibration, GRPO and evaluation
├── src/techrag/         Agent runtime, protocols, retrieval and training
├── tests/               Offline tests and temporary synthetic fixtures
├── .env.example         Optional provider configuration
└── pyproject.toml       Dependencies and CLI entry points
```

## Installation

Use Linux and Python 3.11–3.13. Run commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[train,retrieval,teacher,dev]"
export PYTHONPATH=src:scripts
```

For optional HTML collection, also install `pip install -e ".[pipeline]"`.

## Offline quick start

The bundled FictionalKit sources exercise collection, split assignment and BM25 indexing without model weights, network access or credentials.

```bash
techrag-data collect
techrag-data prepare
techrag-data index
```

Expect five documents, a 3/1/1 train/dev/test split and four indexed chunks in the train/dev index. The generic pipeline uses `configs/pipeline.json` and `configs/base.json`. The benchmark scripts use their own frozen settings.

## Running tests

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts pytest -q -p no:cacheprovider tests
```

The suite builds temporary test inputs for adapter verification, cohort integrity, reward checks and synthetic scoring. Two tokenizer tests and one historical retrieval test skip when their local assets are absent.

## Research configuration

**The release ships code and small examples.** Exact benchmark replay requires separately held snapshots, private rubrics, manifests, transport caches, model files and checkpoints. The runners verify hashes, including some artifacts containing absolute paths or timing data. Fresh training or inference can produce different hashes. The commands below document the original stages for environments with matching inputs.

- Place local models under `models/Qwen3-8B`, `models/bge-m3` and `models/bge-reranker-v2-m3`.
- For live runs, copy `.env.example` to `.env` and set `TEACHER_API_KEY`, `TEACHER_BASE_URL` and `TEACHER_MODEL`. The v3 transport checks the DeepSeek endpoint. The dev and blind reports identify the judge as `deepseek-flash`. The example has a generic model default.
- Configure `DEEPSEEK_API_KEY` separately in `.env.search` for live search. Keep both files local. Calibration, requirement extraction, live tools and judging can incur charges.
- Use fresh destination directories for one-shot stages. Keep the frozen inputs and their original directory layout. Readiness and the distributed experiments require two GPUs.

## Reproduction commands

### 1. LoRA SFT

Supply the audited `snapshot.jsonl` and `summary.json` in the run directory and the corresponding batch checks under `outputs/related-docs-total1500-v1/`.

```bash
python scripts/prepare_campaign_sft_20261206.py
python scripts/train_related_docs_pilot.py train --out outputs/related-docs-sft-current-20261206-v1
```

### 2. Offline retrieval evaluation

The freeze step needs the SFT splits, regression references and both document corpora listed in `scripts/freeze_phase2a_benchmarks.py`. Skip it if the benchmark is already frozen. The reported run used CUDA for reranking. Use `--reranker-device cpu` for a CPU-only run.

```bash
python scripts/freeze_phase2a_benchmarks.py
python scripts/eval_hybrid_retrieval_offline.py --reranker-device cuda --threads 8 --repeats 3
```

The separate fixed-weight comparison uses `python scripts/run_hybrid_retrieval_ab_v1.py run` with its original adapter and seed cache. It runs live inference.

### 3. Reward v3 calibration and readiness

Provide the original controls, task definitions, group records and triage summary under `outputs/agentic-grpo-quality-v2/`, the batch-114 training corpus and the A/B transport cache. The verification command replays stored judge decisions offline. The readiness probe samples 64 completions without updating weights.

```bash
python scripts/build_grpo_train_hybrid.py
python scripts/calibrate_grpo_v3.py
python scripts/prepare_grpo_v3_pool.py
python scripts/verify_grpo_phase3a.py
python scripts/run_grpo_v3_readiness.py
python scripts/report_grpo_v3_readiness.py
```

### 4. Multi-turn GRPO v3

The preparation step checks the frozen pool and readiness artifacts. The two-rank run starts from SFT checkpoint 306 and saves every 40 steps through step 160.

```bash
python scripts/train_agentic_grpo_v3.py prepare
torchrun --standalone --nproc_per_node=2 scripts/train_agentic_grpo_v3.py train
```

### 5. Dev selection and blind ablation

Dev freezing uses the reviewed extraction file at `outputs/grpo-v3-dev-select/extraction/pre_freeze_review.json`. Evaluation also checks the frozen retrieval run and adapter hashes. Freeze rubrics before inference and select the checkpoint on dev before opening the blind evaluation.

```bash
python scripts/run_grpo_v3_dev_select.py freeze
python scripts/run_grpo_v3_dev_select.py run
python scripts/run_final_blind_ablation_v1.py freeze
python scripts/run_final_blind_ablation_v1.py run
```
