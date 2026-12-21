# Experimental results

**Step 160 led development selection with 25 complete responses out of 40. Hybrid SFT led the blind comparison with 24 out of 59.** The paired blind difference for GRPO versus hybrid SFT was −3.39 percentage points (95% CI −11.86 to +6.78). The experiment leaves the direction of that effect uncertain.

The tables summarize archived runs. Each comparison fixes its own questions, model settings and review method. The retrieval A/B and checkpoint selection used different weights and reviewers, so their scores should be compared within each experiment.

## 1. Offline retrieval

Of 40 dev questions, 31 had local labels. The primary labels use cited local chunks where available and observed chunks otherwise. The strict subset contains 22 questions with cited local evidence. The proxy analysis uses every observed local ID, including uncited IDs. These historical labels inherit the earlier retriever’s coverage.

A uses BM25, B adds BGE-M3 with FAISS and reciprocal rank fusion, and C reranks the fused candidates with BGE-Reranker-v2-M3. Recall averages the fraction of target IDs retrieved per question. nDCG uses binary relevance. Selected recall measures the evidence actually returned after preview and token limits.

### Primary labels

| Project | Arm | N | Recall@5 | Recall@10 | nDCG@10 | Selected recall | Empty | Mean ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| overall | A_sparse | 31 | 0.6075 | 0.6720 | 0.5563 | 0.4704 | 0.0000 | 50.0697 | 84.9040 |
| overall | B_hybrid | 31 | 0.6425 | 0.7473 | 0.5646 | 0.3495 | 0.0000 | 134.4742 | 161.6418 |
| overall | C_hybrid_reranker | 31 | 0.7984 | 0.8414 | 0.6492 | 0.5161 | 0.0000 | 1196.4768 | 2065.0295 |
| sentence-transformers | A_sparse | 19 | 0.6754 | 0.7544 | 0.6397 | 0.5570 | 0.0000 | 43.6634 | 73.6626 |
| sentence-transformers | B_hybrid | 19 | 0.6535 | 0.7982 | 0.5962 | 0.3596 | 0.0000 | 133.0028 | 158.6081 |
| sentence-transformers | C_hybrid_reranker | 19 | 0.6974 | 0.7675 | 0.5593 | 0.4211 | 0.0000 | 1049.0182 | 1368.2157 |
| mcp | A_sparse | 12 | 0.5000 | 0.5417 | 0.4243 | 0.3333 | 0.0000 | 60.2131 | 92.7929 |
| mcp | B_hybrid | 12 | 0.6250 | 0.6667 | 0.5145 | 0.3333 | 0.0000 | 136.8039 | 163.2590 |
| mcp | C_hybrid_reranker | 12 | 0.9583 | 0.9583 | 0.7917 | 0.6667 | 0.0000 | 1429.9531 | 2476.6911 |

### Cited local evidence only

| Project | Arm | N | Recall@5 | Recall@10 | nDCG@10 | Selected recall | Empty | Mean ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| overall | A_sparse | 22 | 0.7727 | 0.8182 | 0.6977 | 0.5682 | 0.0000 | 52.1104 | 83.6897 |
| overall | B_hybrid | 22 | 0.7727 | 0.8864 | 0.7008 | 0.4773 | 0.0000 | 130.9969 | 161.2376 |
| overall | C_hybrid_reranker | 22 | 0.9773 | 1.0000 | 0.8096 | 0.6818 | 0.0000 | 1196.4864 | 2070.9737 |
| sentence-transformers | A_sparse | 12 | 0.9167 | 1.0000 | 0.8719 | 0.7083 | 0.0000 | 47.1515 | 81.7729 |
| sentence-transformers | B_hybrid | 12 | 0.8333 | 1.0000 | 0.7959 | 0.5417 | 0.0000 | 128.9274 | 158.7481 |
| sentence-transformers | C_hybrid_reranker | 12 | 0.9583 | 1.0000 | 0.7853 | 0.6667 | 0.0000 | 1050.6205 | 1420.3074 |
| mcp | A_sparse | 10 | 0.6000 | 0.6000 | 0.4887 | 0.4000 | 0.0000 | 58.0610 | 84.9368 |
| mcp | B_hybrid | 10 | 0.7000 | 0.7500 | 0.5867 | 0.4000 | 0.0000 | 133.4802 | 161.5043 |
| mcp | C_hybrid_reranker | 10 | 1.0000 | 1.0000 | 0.8387 | 0.7000 | 0.0000 | 1371.5255 | 2477.0892 |

### All observed local IDs

| Project | Arm | N | Recall@5 | Recall@10 | nDCG@10 | Selected recall | Empty | Mean ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| overall | A_sparse | 31 | 0.4167 | 0.5349 | 0.4406 | 0.3172 | 0.0000 | 50.0697 | 84.9040 |
| overall | B_hybrid | 31 | 0.4677 | 0.6183 | 0.4780 | 0.2849 | 0.0000 | 134.4742 | 161.6418 |
| overall | C_hybrid_reranker | 31 | 0.6263 | 0.7070 | 0.5506 | 0.4167 | 0.0000 | 1196.4768 | 2065.0295 |
| sentence-transformers | A_sparse | 19 | 0.4430 | 0.6096 | 0.4995 | 0.3596 | 0.0000 | 43.6634 | 73.6626 |
| sentence-transformers | B_hybrid | 19 | 0.4474 | 0.6491 | 0.4998 | 0.2807 | 0.0000 | 133.0028 | 158.6081 |
| sentence-transformers | C_hybrid_reranker | 19 | 0.4868 | 0.6184 | 0.4459 | 0.2763 | 0.0000 | 1049.0182 | 1368.2157 |
| mcp | A_sparse | 12 | 0.3750 | 0.4167 | 0.3473 | 0.2500 | 0.0000 | 60.2131 | 92.7929 |
| mcp | B_hybrid | 12 | 0.5000 | 0.5694 | 0.4436 | 0.2917 | 0.0000 | 136.8039 | 163.2590 |
| mcp | C_hybrid_reranker | 12 | 0.8472 | 0.8472 | 0.7164 | 0.6389 | 0.0000 | 1429.9531 | 2476.6911 |

Retrieval used eight CPU threads. Arm C reranked in FP32 on an NVIDIA A800 80 GB. Latencies pool three calls per question after warm-up and include serialization but exclude model and index loading. The aggregate gain masks a trade-off on sentence-transformers, where C had lower primary nDCG and selected recall than A.

## 2. Fixed-weight hybrid A/B on 40 questions

Both arms used the same existing agent adapter without retraining. A local, unblinded Codex review checked the observed evidence for each trajectory. It counted supported, complete responses as F, grounded partial responses as P and failures as X. A normal finish only means the agent emitted a final answer.

| Scope | Arm | F / P / X | Complete | Finished | Mechanical pass | Empty / searches | Calls | Total s | s / question |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | A | 15 / 10 / 15 | 37.5% | 40/40 | 32/40 (80.0%) | 4/85 (4.7%) | 120 | 1092.54 | 27.31 |
| Overall | C | 19 / 10 / 11 | 47.5% | 40/40 | 36/40 (90.0%) | 1/81 (1.2%) | 112 | 1193.67 | 29.84 |
| MCP | A | 8 / 3 / 7 | 44.4% | 18/18 | 13/18 (72.2%) | 4/40 (10.0%) | 54 | 448.25 | 24.90 |
| MCP | C | 11 / 3 / 4 | 61.1% | 18/18 | 15/18 (83.3%) | 1/38 (2.6%) | 50 | 543.82 | 30.21 |
| sentence-transformers | A | 7 / 7 / 8 | 31.8% | 22/22 | 19/22 (86.4%) | 0/45 (0.0%) | 66 | 644.28 | 29.29 |
| sentence-transformers | C | 8 / 7 / 7 | 36.4% | 22/22 | 21/22 (95.5%) | 0/43 (0.0%) | 62 | 649.84 | 29.54 |

C improved nine grades, lost three and tied 28. Five questions became complete and one lost that grade. Mean latency rose by 2.53 seconds. Empty searches use executed local search calls as the denominator, including tool-level interventions. Each arm reached the underlying retriever 78 times.

## 3. Reward v3 calibration

The third round froze the reward after testing 50 original controls, 12 technical errors, seven clean examples and one positive control about mirror wording. Agreement uses the base tier before efficiency penalties.

| Control metric | Observed | Acceptance criterion |
| --- | ---: | ---: |
| Tier matches | 70/70 (100%) | ≥65/70 |
| Known hallucinations graded X | 12/12 | All blocked |
| Dangerous high awards | 0 | 0 |
| Mirror wording control | 1.00 | Full credit |
| Invalid outputs | 0/70 | ≤1 |
| Cumulative requests | 146 | — |
| Mean latency | 1.150 s | — |

The controls were used for calibration. Agreement here does not estimate the judge’s accuracy on new questions.

## 4. Readiness probe

Sixteen prompts generated four rollouts each under SFT step 306 and Arm C. The probe took zero optimizer steps. A valid mixed group has distinct final rewards and no truncation, mask failure or invalid review.

| Gate | Observed | Required |
| --- | ---: | ---: |
| Valid mixed groups | 11/16 | ≥6 |
| Truncated | 0/64 | ≤5% |
| Invalid reviews | 0/54 | ≤5% |
| Verified tool masks | 64/64 | 100% |

| Historical route | Groups | Mixed base | Mixed final | Valid mixed final | Shaping alone |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local | 5 | 4 | 4 | 4 | 0 |
| Mixed | 5 | 3 | 3 | 3 | 0 |
| Clarification | 4 | 3 | 3 | 3 | 0 |
| Direct | 2 | 1 | 1 | 1 | 0 |
| All | 16 | 11 | 11 | 11 | 0 |

| Verdict | Base reward | Rollouts |
| --- | ---: | ---: |
| Full answer | 1 | 14 |
| Correct clarification | 1 | 6 |
| Correct direct answer | 1 | 1 |
| Partial | 0.2 | 3 |
| Early stop | 0.05 | 0 |
| Mechanical failure | 0 | 10 |
| Semantic failure | 0 | 30 |
| Invalid | Quarantine | 0 |

Mechanical checks passed on 54/64. Nine failures involved non-verbatim quotes and one involved invalid JSON. The judge flagged unsupported claims in 21 trajectories. The mask audit covered 28,300 policy tokens and 139,148 tool and template tokens. Of 21 full-credit responses, one received 0.97 after shaping.

Reviewers found potential false negatives when a response qualified missing evidence (G05) and when a historical page conflicted with a local version (G07). Passing the numeric gates did not resolve those issues.

## 5. GRPO training stability

The training filter set aside 17 of 128 prompts before sampling, leaving 111. Both DDP ranks started from step 306. Each step sampled two groups of four. The table aggregates consecutive blocks of the original per-step metrics. KL and gradient norm columns show means and maxima.

| Steps | Base | Final | KL mean / max | Grad norm mean / max | Mixed groups | Quarantined groups | Mask checks by step | Judge calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–40 | 0.361719 | 0.361656 | 0.001866 / 0.011562 | 0.033023 / 0.063565 | 46 | 1 | 39/40 | 253 |
| 41–80 | 0.499063 | 0.485906 | 0.015802 / 0.524076 | 0.466703 / 17.545237 | 38 | 4 | 36/40 | 266 |
| 81–120 | 0.377188 | 0.374063 | 0.003062 / 0.005595 | 0.036401 / 0.122901 | 45 | 1 | 39/40 | 258 |
| 121–160 | 0.407344 | 0.402344 | 0.002609 / 0.003910 | 0.032262 / 0.089035 | 46 | 2 | 38/40 | 255 |
| 1–160 | 0.411328 | 0.405992 | 0.005835 / 0.524076 | 0.142097 / 17.545237 | 175 | 8 | 152/160 | 1032 |

All 160 steps completed, covering 320 groups and 1,280 rollouts. No truncations, API errors or invalid reviews were logged. Eight steps had a mask check failure. The trainer zeroed the affected groups’ rewards and loss masks. All logged losses, KL values and gradient norms were finite. The final adapter contained 504 finite FP32 tensors and its L2 change from initialization was 0.248045.

## 6. Cross-domain dev checkpoint selection

The five arms used Arm C and the frozen v3 judge. Complete means **F** (full technical answer), **C** (correct clarification) or **D** (correct direct answer). P represents reasonable partial credit. Early stops are separate. Mechanical failures bypass semantic review. Flagged counts trajectories with nonempty `ungrounded_claims` and can overlap semantic failures. Percentages use all questions in the group.

The selection rule ranked only GRPO checkpoints. It prioritized completion, then mean base reward, regression checks, mechanical pass rate, final reward and efficiency. The order was 160, 120, 80, 40. The judge made 141 requests.

### Overall (40)

| Arm | F/C/D | Complete | P | Early | Mechanical failures | Semantic failures | Flagged | Mechanical pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sft_306 | 22/0/0 | 55.00% | 0 (0.00%) | 0 | 7 | 11 | 8 (20.00%) | 82.50% |
| grpo_40 | 22/0/0 | 55.00% | 1 (2.50%) | 0 | 7 | 10 | 8 (20.00%) | 82.50% |
| grpo_80 | 22/1/0 | 57.50% | 0 (0.00%) | 0 | 7 | 10 | 8 (20.00%) | 82.50% |
| grpo_120 | 23/1/0 | 60.00% | 0 (0.00%) | 0 | 5 | 11 | 9 (22.50%) | 87.50% |
| grpo_160 | 24/1/0 | 62.50% | 0 (0.00%) | 0 | 6 | 9 | 8 (20.00%) | 85.00% |

| Arm | Base | Final | Calls | Repeats | Mean input tokens | Mean s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sft_306 | 0.5500 | 0.5447 | 124 | 2 | 10269.3 | 31.82 |
| grpo_40 | 0.5550 | 0.5523 | 111 | 1 | 9150.6 | 29.84 |
| grpo_80 | 0.5750 | 0.5737 | 112 | 0 | 9055.9 | 31.32 |
| grpo_120 | 0.6000 | 0.5998 | 107 | 1 | 8466.1 | 33.87 |
| grpo_160 | 0.6250 | 0.6242 | 109 | 0 | 8563.3 | 31.76 |

### MCP (18)

| Arm | F/C/D | Complete | P | Early | Mechanical failures | Semantic failures | Flagged | Mechanical pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sft_306 | 9/0/0 | 50.00% | 0 (0.00%) | 0 | 4 | 5 | 2 (11.11%) | 77.78% |
| grpo_40 | 9/0/0 | 50.00% | 0 (0.00%) | 0 | 6 | 3 | 1 (5.56%) | 66.67% |
| grpo_80 | 8/0/0 | 44.44% | 0 (0.00%) | 0 | 5 | 5 | 3 (16.67%) | 72.22% |
| grpo_120 | 9/0/0 | 50.00% | 0 (0.00%) | 0 | 3 | 6 | 4 (22.22%) | 83.33% |
| grpo_160 | 9/0/0 | 50.00% | 0 (0.00%) | 0 | 4 | 5 | 4 (22.22%) | 77.78% |

| Arm | Base | Final | Calls | Repeats | Mean input tokens | Mean s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sft_306 | 0.5000 | 0.4994 | 51 | 1 | 9334.7 | 30.36 |
| grpo_40 | 0.5000 | 0.5000 | 45 | 0 | 8349.9 | 30.26 |
| grpo_80 | 0.4444 | 0.4444 | 51 | 0 | 9533.8 | 32.05 |
| grpo_120 | 0.5000 | 0.5000 | 51 | 1 | 9228.7 | 41.44 |
| grpo_160 | 0.5000 | 0.5000 | 51 | 0 | 9046.1 | 33.36 |

### Sentence Transformers (22)

| Arm | F/C/D | Complete | P | Early | Mechanical failures | Semantic failures | Flagged | Mechanical pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sft_306 | 13/0/0 | 59.09% | 0 (0.00%) | 0 | 3 | 6 | 6 (27.27%) | 86.36% |
| grpo_40 | 13/0/0 | 59.09% | 1 (4.55%) | 0 | 1 | 7 | 7 (31.82%) | 95.45% |
| grpo_80 | 14/1/0 | 68.18% | 0 (0.00%) | 0 | 2 | 5 | 5 (22.73%) | 90.91% |
| grpo_120 | 14/1/0 | 68.18% | 0 (0.00%) | 0 | 2 | 5 | 5 (22.73%) | 90.91% |
| grpo_160 | 15/1/0 | 72.73% | 0 (0.00%) | 0 | 2 | 4 | 4 (18.18%) | 90.91% |

| Arm | Base | Final | Calls | Repeats | Mean input tokens | Mean s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sft_306 | 0.5909 | 0.5818 | 73 | 1 | 11034.0 | 33.01 |
| grpo_40 | 0.6000 | 0.5950 | 66 | 1 | 9805.6 | 29.49 |
| grpo_80 | 0.6818 | 0.6795 | 61 | 0 | 8664.9 | 30.73 |
| grpo_120 | 0.6818 | 0.6814 | 56 | 0 | 7842.2 | 27.68 |
| grpo_160 | 0.7273 | 0.7259 | 58 | 0 | 8168.3 | 30.45 |

## 7. Blind five-arm ablation

All arms used Qwen3-8B, greedy decoding, 4,096 new tokens, a 16,384-token context and zero inference retries. Single RAG ran one BM25 search on the original question and generated once. Adaptive arms had four tools and up to eight calls. The judge saw neither the arm nor its weights. Acceptable includes complete responses and P. Calls count executions, repeats count duplicate proposals, and input tokens accumulate across turns. Timing includes generation and retrieval and excludes loading and judging.

Paired intervals resample question-level completion differences with replacement 2,000 times using seed 20261221. The bounds are the 2.5th and 97.5th percentiles. Effects are candidate minus baseline in percentage points (pp).

### All 59 questions

| Arm | F/C/D | Complete | P | Acceptable | Early | Mechanical failures | Semantic failures | Flagged | Mechanical pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base_single_rag | 5/4/4 | 22.03% | 0 (0.00%) | 22.03% | 0 | 33 | 13 | 9 (15.25%) | 44.07% |
| base_agent_sparse | 4/0/3 | 11.86% | 0 (0.00%) | 11.86% | 1 | 33 | 18 | 12 (20.34%) | 44.07% |
| sft_306_sparse | 16/2/5 | 38.98% | 1 (1.69%) | 40.68% | 1 | 19 | 15 | 11 (18.64%) | 67.80% |
| sft_306_armc | 18/1/5 | 40.68% | 2 (3.39%) | 44.07% | 1 | 15 | 17 | 9 (15.25%) | 74.58% |
| grpo_160_armc | 15/2/5 | 37.29% | 2 (3.39%) | 40.68% | 1 | 19 | 15 | 8 (13.56%) | 67.80% |

| Arm | Base | Final | Calls | Repeats | Mean input tokens | Mean s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base_single_rag | 0.2203 | 0.2203 | 59 | 0 | 1796.7 | 4.99 |
| base_agent_sparse | 0.1195 | 0.1195 | 190 | 30 | 13741.4 | 13.19 |
| sft_306_sparse | 0.3941 | 0.3931 | 131 | 1 | 7175.9 | 23.17 |
| sft_306_armc | 0.4144 | 0.4136 | 130 | 0 | 7217.7 | 28.77 |
| grpo_160_armc | 0.3805 | 0.3805 | 115 | 0 | 6134.6 | 27.54 |

| Candidate | Baseline | Wins / losses / ties | Change (pp) | 95% CI (pp) |
| --- | ---: | ---: | ---: | ---: |
| sft_306_sparse | base_agent_sparse | 16/0/43 | +27.12 | [+16.95, +38.98] |
| sft_306_armc | sft_306_sparse | 3/2/54 | +1.69 | [-5.08, +8.47] |
| grpo_160_armc | sft_306_armc | 3/5/51 | -3.39 | [-11.86, +6.78] |
| grpo_160_armc | base_single_rag | 12/3/44 | +15.25 | [+3.39, +27.12] |
| grpo_160_armc | base_agent_sparse | 15/0/44 | +25.42 | [+15.25, +35.59] |

### 56 questions after deduplication

Each of three normalized duplicate pairs contributes only its first occurrence.

| Arm | F/C/D | Complete | P | Acceptable | Early | Mechanical failures | Semantic failures | Flagged | Mechanical pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base_single_rag | 5/4/4 | 23.21% | 0 (0.00%) | 23.21% | 0 | 30 | 13 | 9 (16.07%) | 46.43% |
| base_agent_sparse | 4/0/3 | 12.50% | 0 (0.00%) | 12.50% | 1 | 33 | 15 | 10 (17.86%) | 41.07% |
| sft_306_sparse | 16/2/5 | 41.07% | 1 (1.79%) | 42.86% | 1 | 17 | 14 | 10 (17.86%) | 69.64% |
| sft_306_armc | 18/1/5 | 42.86% | 2 (3.57%) | 46.43% | 1 | 13 | 16 | 8 (14.29%) | 76.79% |
| grpo_160_armc | 15/2/5 | 39.29% | 2 (3.57%) | 42.86% | 1 | 16 | 15 | 8 (14.29%) | 71.43% |

| Arm | Base | Final | Calls | Repeats | Mean input tokens | Mean s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base_single_rag | 0.2321 | 0.2321 | 56 | 0 | 1788.1 | 4.95 |
| base_agent_sparse | 0.1259 | 0.1259 | 182 | 30 | 13776.4 | 13.29 |
| sft_306_sparse | 0.4152 | 0.4141 | 125 | 1 | 7260.8 | 23.03 |
| sft_306_armc | 0.4366 | 0.4357 | 124 | 0 | 7310.3 | 28.56 |
| grpo_160_armc | 0.4009 | 0.4009 | 109 | 0 | 6169.1 | 27.20 |

| Candidate | Baseline | Wins / losses / ties | Change (pp) | 95% CI (pp) |
| --- | ---: | ---: | ---: | ---: |
| sft_306_sparse | base_agent_sparse | 16/0/40 | +28.57 | [+17.86, +41.07] |
| sft_306_armc | sft_306_sparse | 3/2/51 | +1.79 | [-5.36, +8.93] |
| grpo_160_armc | sft_306_armc | 3/5/48 | -3.57 | [-14.29, +5.36] |
| grpo_160_armc | base_single_rag | 12/3/41 | +16.07 | [+3.57, +28.57] |
| grpo_160_armc | base_agent_sparse | 15/0/41 | +26.79 | [+16.07, +39.29] |

### Cost on the 19 questions both Arm C policies solved

The shared set was unchanged after deduplication.

| Arm | Calls | Repeats | Mean input tokens | Mean s |
| --- | ---: | ---: | ---: | ---: |
| sft_306_armc | 33 | 0 | 5536.6 | 21.57 |
| grpo_160_armc | 28 | 0 | 4599.9 | 20.10 |

### MCP local (33)

| Arm | F/C/D | Complete | P | Acceptable | Mechanical pass | Calls | Zero calls | Correct with zero calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base_single_rag | 5/0/0 | 15.15% | 0.00% | 15.15% | 30.30% | 33 | 0.00% | — |
| base_agent_sparse | 4/0/0 | 12.12% | 0.00% | 12.12% | 30.30% | 79 | 0.00% | — |
| sft_306_sparse | 15/0/0 | 45.45% | 0.00% | 45.45% | 66.67% | 66 | 0.00% | — |
| sft_306_armc | 16/0/0 | 48.48% | 3.03% | 51.52% | 75.76% | 69 | 0.00% | — |
| grpo_160_armc | 14/0/0 | 42.42% | 3.03% | 45.45% | 66.67% | 66 | 0.00% | — |

### MCP mixed (12)

| Arm | F/C/D | Complete | P | Acceptable | Mechanical pass | Calls | Zero calls | Correct with zero calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base_single_rag | 0/0/0 | 0.00% | 0.00% | 0.00% | 25.00% | 12 | 0.00% | — |
| base_agent_sparse | 0/0/0 | 0.00% | 0.00% | 0.00% | 50.00% | 59 | 0.00% | — |
| sft_306_sparse | 1/0/0 | 8.33% | 8.33% | 16.67% | 58.33% | 46 | 0.00% | — |
| sft_306_armc | 2/0/0 | 16.67% | 8.33% | 25.00% | 58.33% | 45 | 0.00% | — |
| grpo_160_armc | 1/0/0 | 8.33% | 8.33% | 16.67% | 41.67% | 37 | 0.00% | — |

### Clarification (9)

| Arm | F/C/D | Complete | P | Acceptable | Mechanical pass | Calls | Zero calls | Correct with zero calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base_single_rag | 0/4/0 | 44.44% | 0.00% | 44.44% | 100.00% | 9 | 0.00% | — |
| base_agent_sparse | 0/0/0 | 0.00% | 0.00% | 0.00% | 77.78% | 52 | 0.00% | — |
| sft_306_sparse | 0/2/0 | 22.22% | 0.00% | 22.22% | 66.67% | 17 | 22.22% | — |
| sft_306_armc | 0/1/0 | 11.11% | 0.00% | 11.11% | 77.78% | 14 | 22.22% | — |
| grpo_160_armc | 0/2/0 | 22.22% | 0.00% | 22.22% | 88.89% | 12 | 33.33% | — |

### Direct (5)

| Arm | F/C/D | Complete | P | Acceptable | Mechanical pass | Calls | Zero calls | Correct with zero calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base_single_rag | 0/0/4 | 80.00% | 0.00% | 80.00% | 80.00% | 5 | 0.00% | 0.00% |
| base_agent_sparse | 0/0/3 | 60.00% | 0.00% | 60.00% | 60.00% | 0 | 100.00% | 60.00% |
| sft_306_sparse | 0/0/5 | 100.00% | 0.00% | 100.00% | 100.00% | 2 | 80.00% | 80.00% |
| sft_306_armc | 0/0/5 | 100.00% | 0.00% | 100.00% | 100.00% | 2 | 80.00% | 80.00% |
| grpo_160_armc | 0/0/5 | 100.00% | 0.00% | 100.00% | 100.00% | 0 | 100.00% | 100.00% |

### Interpretation and limits

The largest isolated improvement came from SFT over the sparse base agent. Both the retrieval upgrade and GRPO intervals include zero. GRPO used fewer tools and input tokens than hybrid SFT on the shared successes. Only one of 12 mixed questions was fully solved by GRPO, and clarification remained difficult.

The blind review covered 295 trajectories and used 161 judge requests including failed attempts. Rubric extraction used 60 requests for 45 technical questions. Three needed supplementary frozen snapshots. Fourteen supplemental items used private checks directly and carried an unreviewed flag. Historical references and automated judgments can be wrong. Question and ID isolation allows shared underlying documents. The intervals cover question sampling for one run, exclude training and judge variability, and have no multiple-comparison adjustment.

## Audit trail

The archived reports below identify the source of each table. The release excludes raw trajectories, rubrics, caches and model files.

| Experiment | Source under `outputs/` |
| --- | --- |
| Retrieval | `benchmarks/eval-dev-retrieval-v1/OFFLINE_RETRIEVAL_REPORT.md` |
| Fixed-weight A/B | `hybrid-retrieval-ab-v1/semantic_review_v1/REPORT.md` |
| Calibration | `agentic-grpo-v3-prep/calibration-v3/CALIBRATION_REPORT.md` |
| Readiness | `agentic-grpo-v3-readiness/READINESS_REPORT.md` |
| Training | `agentic-grpo-v3-train/{dataset_manifest.json,metrics.jsonl,training_complete.json}` |
| Dev | `grpo-v3-dev-select/DEV_SELECTION_REPORT.md` |
| Blind | `final-blind-ablation-v1/FINAL_ABLATION_REPORT.md` |

| Blind artifact | SHA-256 |
| --- | ---: |
| public_tasks.jsonl | `f8d6d3c3b19b5ce2e6193121005d4a024e478088360f0549bddb1aba671b162c` |
| private_references.jsonl | `1229d06775b4042a3c83630859fdb07ef647a733a9aebd4e6f09a94bf174fd21` |
| manifest.json | `73d89f6f18804649e80a1145d8fd781b7fff6eb007e6438d984a6f1403831e99` |
| sft_306 | `68a56cf76de06208e728ffb24f789d5a481aa1524ac9a4f3316ba914aece2585` |
| grpo_160 | `40e6ff7b990a17e76352ecd034328046a7be7eaaa00a3504a1d365cee8c3e785` |
| Reward v3 | `61bfc7ce59fd8c26fad1793db01702a71e0d5765b0aaf67099d380fbcf46d481` |
| blind_rubrics.jsonl | `75e9b776860edfd0dfd59fa8a09fc3ba702b46c83d52e7ab94b029f3a65016e2` |
| plan.json | `69fc16530d27261367eb834a4065e63ab54b0069f4c95413b321790e7d1c1d9d` |
