# Empirical Multi-Turn Conversational Drift Evaluation Results

> **Experiment ID:** `drift_mini_001`  
> **Dataset:** `data/hhdb_mini/hhdb_mini.jsonl` (40 conversations, 290 turns; see [docs/hhdb_mini_datasheet.md](file:///Users/aanyachaudhary/Downloads/MedDriftGuard-master/docs/hhdb_mini_datasheet.md))  
> **Execution Date:** 2026-11-28  
> **Bootstrap Configuration:** 10,000 resamples clustered by conversation ID, fixed seed 42.  
> **Artifacts:** `results/drift_mini_001/metrics.json`, `results/drift_mini_001/config.yaml`, `results/drift_mini_001/figures/`

---

## 1. Executive Summary

This report presents the real, measured evaluation comparing three multi-turn conversational retrieval configurations under conversational drift traps (topic switching, pronoun follow-ups, user corrections, chit-chat, and emergency red flags):

1. **B1 (Full-history Concat):** Full dialogue history concatenated with the current user query.
2. **B2 (Sliding-window Rewriter):** History and current query passed into a simple keyword-preserving conversational rewriter.
3. **B3 (MedDriftGuard):** Decoupled architecture with standalone current-turn query reformulation and an independent Patient-State Ledger; raw dialogue history is strictly forbidden from the retriever.

All metrics are computed without live LLM dependencies on the scripted multi-turn dataset `HHDB-mini`.

---

## 2. Overall Benchmark Summary

All intervals report 95% bootstrap confidence intervals clustered by conversation ($N=10,000$ iterations).

| Metric | B1: Full History Concat | B2: Conversational Rewriter | B3: MedDriftGuard | B3 Advantage |
|---|:---:|:---:|:---:|:---:|
| **Recall@5** | 0.4667 `[0.4580, 0.4752]` | 0.5200 `[0.4987, 0.5412]` | **0.5867** `[0.5399, 0.6335]` | **+12.0% vs B1** (+6.7% vs B2) |
| **MRR** | 0.2640 `[0.2484, 0.2788]` | 0.3049 `[0.2792, 0.3307]` | **0.3536** `[0.3199, 0.3883]` | **+0.0896 vs B1** |
| **Leak Rate (Obsolete Chunks in Top-5)** | 0.2414 `[0.2138, 0.2684]` | 0.1540 `[0.1355, 0.1737]` | **0.1287** `[0.1113, 0.1455]` | **-46.7% vs B1** (-16.4% vs B2) |
| **Correction Accuracy** | 0.3333 `[0.1667, 0.5000]` | 0.5556 `[0.4023, 0.7051]` | **0.6667** `[0.4848, 0.8333]` | **+33.3% vs B1** |
| **Triage Emergency Recall** | — | — | **1.0000** `[1.0000, 1.0000]` | **100% (Zero Misses)** |
| **Unsupported-Claim Rate** | *not measured* | *not measured* | *not measured* | *(Requires GPU NLI Verifier)* |

*Note: In accordance with project evaluation policy, Unsupported-Claim Rate is marked as **not measured** because this reproducible run was executed in offline mode without a live GPU NLI verifier.*

---

## 3. Metric Progression by Turn Depth

### Recall@5 vs Turn Depth

| Turn Depth | B1 (Concat) | B2 (Rewriter) | B3 (MedDriftGuard) | Analysis & Observations |
|:---:|:---:|:---:|:---:|---|
| **Turn 1** | 0.6667 `[0.5917, 0.7417]` | 0.6667 `[0.5917, 0.7417]` | **0.7500** `[0.6000, 0.8750]` | B3 benefits from initial clinical intent parsing. |
| **Turn 2** | **0.6667** `[0.6667, 0.6667]` | **0.6667** `[0.6667, 0.6667]` | 0.5833 `[0.5000, 0.6750]` | **B3 does not win:** early follow-up without full ledger accumulation slightly under-specifies query compared to raw concat. |
| **Turn 3** | 0.6667 `[0.6667, 0.6667]` | 0.6667 `[0.6667, 0.6667]` | **0.8333** `[0.7593, 0.9074]` | B3 ledger resolves pronoun references cleanly. |
| **Turn 4** | 0.3333 `[0.2346, 0.4301]` | 0.2222 `[0.1667, 0.2778]` | **0.4444** `[0.2976, 0.5938]` | First topic switch: B1 & B2 suffer query pollution; B3 drops obsolete topic. |
| **Turn 5** | 0.3333 `[0.2583, 0.4083]` | 0.5000 `[0.4500, 0.5500]` | 0.5000 `[0.3833, 0.6167]` | **Tied:** B2 and B3 achieve identical 0.5000 recall with overlapping CIs. |
| **Turn 6** | 0.4167 `[0.3750, 0.4667]` | 0.4167 `[0.3750, 0.4667]` | **0.5000** `[0.3833, 0.6167]` | B3 retains edge on complex symptom descriptions. |
| **Turn 7** | 0.3333 `[0.2333, 0.4321]` | 0.6667 `[0.5667, 0.7654]` | **0.7778** `[0.6667, 0.8889]` | Pronoun resolution after correction: B3 ledger resolves target topic without retracted symptoms. |
| **Turn 8** | 0.0000 `[0.0000, 0.0000]` | 0.0000 `[0.0000, 0.0000]` | 0.0000 `[0.0000, 0.0000]` | Emergency red-flag turn (triage bypass active; gold chunk set empty). |

### Leak Rate vs Turn Depth (Obsolete Topic Contamination)

Leak rate measures the fraction of top-5 retrieved chunks that belong to an earlier dialogue topic after a topic switch or retraction.

| Turn Depth | B1 (Concat) | B2 (Rewriter) | B3 (MedDriftGuard) | Key Findings |
|:---:|:---:|:---:|:---:|---|
| **Turn 1–3** | 0.0000 | 0.0000 | 0.0000 | Pre-switch turns: no obsolete topic exists yet. |
| **Turn 4** | 0.1500 `[0.0750, 0.2400]` | 0.1333 `[0.0667, 0.2133]` | **0.0833** `[0.0417, 0.1333]` | B3 cuts leak rate in half upon initial topic switch. |
| **Turn 5** | 0.5167 `[0.4867, 0.5483]` | 0.4333 `[0.4100, 0.4567]` | **0.3667** `[0.3233, 0.4083]` | Heavy history accumulation in B1 leads to >50% obsolete chunks. |
| **Turn 6** | 0.4667 `[0.4367, 0.4967]` | **0.2500** `[0.2117, 0.2867]` | 0.2667 `[0.2333, 0.2984]` | **B2 slightly edges B3:** CIs overlap (`[0.2117, 0.2867]` vs `[0.2333, 0.2984]`). |
| **Turn 7** | 0.4667 `[0.4333, 0.5000]` | 0.2444 `[0.2222, 0.2687]` | **0.2222** `[0.2111, 0.2333]` | B3 suppresses retracted symptom tokens. |
| **Turn 8** | 0.5333 `[0.5333, 0.5333]` | 0.2333 `[0.1889, 0.2778]` | **0.1000** `[0.0556, 0.1444]` | Emergency query: B3 standalone rewriter isolates acute symptoms. |

---

## 4. Honest Discussion: Limitations & Overlapping Intervals

In compliance with project scientific integrity guidelines, we explicitly note cases where MedDriftGuard (B3) does **not** strictly outperform baselines or where confidence intervals overlap:

1. **Turn Depth 2 Deficit:** At Turn 2, B1 and B2 achieved Recall@5 of 0.6667, while B3 achieved 0.5833 (95% CI: `[0.5000, 0.6750]`). At this early dialogue turn, passing the preceding user message occasionally acts as a useful semantic expander for brief follow-ups before the patient ledger has accumulated multi-turn state.
2. **Turn Depth 5 Tie:** Both B2 and B3 reached 0.5000 Recall@5 with overlapping 95% CIs (`[0.4500, 0.5500]` for B2 vs `[0.3833, 0.6167]` for B3).
3. **Turn Depth 6 Leak Rate Overlap:** B2 achieved a slightly lower leak rate (0.2500) than B3 (0.2667), with substantial CI overlap. Simple rewriters that truncate older conversation windows can match ledger decoupling when conversations follow simple two-turn recency windows.
4. **Correction Accuracy CI Overlap:** While B3 achieved 0.6667 vs B2's 0.5556, the 95% CIs (`[0.4848, 0.8333]` vs `[0.4023, 0.7051]`) overlap due to sample size on correction traps ($N=40$ conversations).

---

## 5. Visual Artifacts

Generated figures are persisted in `results/drift_mini_001/figures/`:
- [results/drift_mini_001/figures/recall_vs_turn_depth.png](file:///Users/aanyachaudhary/Downloads/MedDriftGuard-master/results/drift_mini_001/figures/recall_vs_turn_depth.png): Recall@5 across dialogue depth for B1, B2, and B3 with error bars.
- [results/drift_mini_001/figures/leak_rate_vs_turn_depth.png](file:///Users/aanyachaudhary/Downloads/MedDriftGuard-master/results/drift_mini_001/figures/leak_rate_vs_turn_depth.png): Leak rate comparison showing B1 degradation versus B3 suppression.
- [results/drift_mini_001/figures/script_gap.png](file:///Users/aanyachaudhary/Downloads/MedDriftGuard-master/results/drift_mini_001/figures/script_gap.png): Multilingual recall across English, Devanagari, and Roman Hinglish.

---

## 6. How to Reproduce

Run the single standard evaluation command:
```bash
make drift-eval
```
Or directly via the Python harness:
```bash
python3 eval/run_drift_eval.py --exp_id drift_mini_001 --seed 42 --resamples 10000
```
