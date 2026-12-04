# Experimental Results (30 November 2026)

**Adopted after these experiments:** `HYBRID_ALPHA=0.7` and `GROQ_REASONING_EFFORT=low` are now the defaults. The confidence experiment was re-run at alpha 0.7: minimum confidence **0.72** (0.60 at alpha 0.5), still zero escalations; AUCs: current score 0.723 / 0.869, cosine 0.712 / 0.999. Section 2 below describes the alpha 0.5 run.

Every number here comes from a script in this repository and the JSON it writes to
`evaluation/results/`. Figures are in `evaluation/figures/` (PNG for slides, PDF for the LaTeX report).

```
python evaluation/retrieval_eval.py                      # retrieval + confidence (offline)
python scripts/measure_latency.py <label> <out.json>     # live latency (running stack, uses LLM quota)
python scripts/train_intent_classifier.py                # intent classifier
python evaluation/plots.py                               # all figures
```

## 1. Retrieval method comparison

**Setup.** 38 knowledge-base documents; 936 labelled queries (918 LLM-written dataset v2 messages in their
English form, labelled through the situation each was written from, plus 18 hand-written ones); stratified
into 454 development and 482 test queries. `alpha` is chosen on development and reported on test. Intervals
are bootstrap 95%. Metrics: Hit@1, Hit@3 (the response agent puts three documents in the prompt), MRR@5.

| Method (test split) | Hit@1 | Hit@3 | MRR@5 |
|---|---|---|---|
| BM25 only | 0.475 | 0.703 | 0.601 |
| Dense only, LSA (offline baseline) | 0.569 | 0.792 | 0.686 |
| Dense only, bge-small | 0.680 | 0.900 | 0.793 |
| Hybrid BM25 + LSA, alpha 0.5 | 0.560 | 0.780 | 0.684 |
| Hybrid BM25 + bge-small, alpha 0.5 (current setting) | 0.662 | 0.902 | 0.779 |
| **Hybrid BM25 + bge-small, alpha 0.7 (tuned)** | **0.701** | **0.925** | **0.811** |

Figures: `fig_retrieval_methods`, `fig_alpha_sweep`.

**What can be claimed**
- Pretrained dense embeddings and the hybrid are clearly better than BM25 alone (hybrid at 0.5 minus BM25:
  MRR +0.177, 95% CI +0.150 to +0.205).
- **At the current alpha 0.5 the hybrid is not better than dense retrieval alone** (MRR -0.014, CI -0.041 to
  +0.012). The report should not claim that hybrid retrieval beats dense retrieval at the present setting.
- Tuning to alpha 0.7 improves on 0.5 (MRR +0.032, CI +0.016 to +0.047) and edges out dense-only on Hit@3
  (+0.025, CI +0.006 to +0.046); on MRR and Hit@1 the difference from dense-only is not significant.

## 2. Confidence score and escalation

**Finding: with a live LLM, low-confidence escalation cannot fire.** Retrieval scores are min-max normalised
within each query's own candidates, so the best dense match is always 1.0 and the top hybrid score at alpha 0.5
can never fall below 0.5. With the live providers' fixed confidence hint of 0.75, the lowest possible score is
0.6 x 0.5 + 0.4 x 0.75 = **0.60**, above the 0.55 threshold.

Measured on 966 queries (including 30 off-topic ones): minimum confidence **0.600**, escalated by confidence
**0**. All 30 off-topic questions are also routed to the `general` intent, which skips retrieval and scores
0.75. The automated tests did not reveal this because the mock provider reports lower hints (0.7 and 0.4).
Escalation in the live system currently happens only through the output guardrails or an LLM failure.

Figure: `fig_confidence_distribution`.

**Which signal would work?** (ROC AUC on test; 0.5 is chance)

| Signal | Right document retrieved? | Question in scope? |
|---|---|---|
| Current score (relative) | 0.748 | 0.870 |
| BM25 top score | 0.570 | 0.998 |
| Cosine margin | 0.711 | 0.727 |
| Cosine similarity of top document | 0.725 | 0.999 |
| Calibrated logistic model | 0.722 | 1.000 |

- No signal predicts *retrieving the wrong document* well; the current score is as good as any (about 0.75).
  The problem is where the threshold sits, not the ranking of that score.
- Absolute signals detect *off-topic questions* almost perfectly. A rule "escalate when the best cosine
  similarity is below 0.597" (cut chosen on development) caught every off-topic test query while wrongly
  escalating 1.2% of in-scope ones. **These off-topic queries are easy** (weather, jokes, recipes) and there
  are only 15 in test; support-sounding but unanswerable questions would be harder and were not tested.

Figures: `fig_confidence_signals`, `fig_escalation_tradeoff`.

## 3. Response time on the deployed stack (PR-1)

Live `openai/gpt-oss-120b` through Groq, requests spaced under the rate limit, fallback answers excluded
(there were none).

| | n | Mean | p95 | Over 3 s |
|---|---|---|---|---|
| English, default reasoning effort | 10 | 1.90 s | 4.88 s | 1 |
| Hindi, default | 8 | 3.66 s | 7.10 s | 7 |
| English, `GROQ_REASONING_EFFORT=low` | 10 | 0.98 s | 1.47 s | 0 |
| Hindi, low | 8 | 2.90 s | 3.26 s | 3 |

- At the default setting the Hindi path does **not** meet PR-1; the earlier figure of 2,296 ms did not reproduce.
- With low effort both means are under 3 s, Hindi only narrowly. About 1.9 s of the Hindi time is outside the
  model, mostly live translation.
- Small samples, one machine, one time of day.

Figure: `fig_latency`.

## 4. Intent classification

**Latest run (879 rows; 712 train, 83 test):** keyword 43.4%, learned 96.4%, hybrid 84.3% accuracy; hand-written 20: 100% / 90% / 100%. Train and test come from the same generator, so the learned figure is likely optimistic. The paragraph below is the earlier, smaller run.

Trained on 283 and tested on **35** queries from a partially generated dataset v2; to be re-run on the full set.
Keyword rules 42.9% accuracy, learned TF-IDF + logistic regression 88.6%, hybrid 88.6% (hybrid keeps all 20
hand-written queries correct). Figures: `fig_intent_f1`, `fig_intent_confusion`.

## Limitations of these experiments

- Queries are written by language models, not customers.
- Relevance labels were assigned per situation by the AI assistant that built the harness
  (`evaluation/retrieval_labels.json`); **a team member should spot-check them** before these figures are quoted.
- Queries from the same situation are related, so the confidence intervals are somewhat optimistic.
- A 38-document corpus is small; the absolute numbers will not transfer to a large knowledge base.
- Response quality of the generated answers is not measured here.
