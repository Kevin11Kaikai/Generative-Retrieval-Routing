# Evaluation protocol and results

[Project overview](../README.md) · [Training and sources](training.md)

## Experimental design

The task is to predict the next **rated item**. Each request has one held-out target. The rating value does not enter the ranking metric. For a target at rank `r` from 1 through 10, the utility is `1 / log2(1 + r)`. A miss has utility zero. With a single relevant item, this is NDCG@10. Recall@10 is the fraction of requests with a hit.

**Retrieval.** The [graph](../src/transfer/graph.py) counts co-occurrences in training histories, discounts popular items and scores neighbors of up to five recent items. Validation selects support normalization and recency decay. [TIGER](../src/transfer/training.py) uses up to 20 prior items. Each supplies four tokens. The [fusion rule](../src/evaluation/beauty_hybrid.py) combines the top 20 items from each list, then keeps ten. An item present in both gets both contributions. Missing entries contribute zero.

**Training signal.** If the graph ranks the target eighth and fusion loses it, the label is −0.3155. If the graph misses and fusion ranks it fifth, the label is +0.3869. These illustrative cases show why simply predicting a graph miss can misallocate calls. Both rankings are observed offline for training. The scoring function needs only information available before a call.

| Stage | Data | Use |
|---|---|---|
| Base training | 2014 release, 5-core | Fit the graph and retrievers. Choose checkpoints on a validation subset, then tune graph and fusion settings on separate validation users. |
| Router fitting | Aug 2014–Dec 2015 | Fit signed-gain predictors against frozen retrievers. |
| Calibration | 2016 | Select the router and calibrate a separate threshold for sequential replay. |
| Primary evaluation | 2017 | Compare equal call counts in Toys and Sports. |
| Later evaluation | Jan–Sep 2018 | Repeat without refitting. |

The time windows after July 2014 use the 2018 release. Item IDs link the catalogs. Reviewers are never joined across releases. For each category, use the first eligible rating per reviewer in each window, requiring mapped history on a strictly earlier day. Keep targets outside the catalog. See [cohort counts](../evidence/cohorts.csv) and [selection rules](../configs/transfer/cohort.json).

## What the budget buys

For each request let `g` be graph utility, `f` fused utility and `a` the decision to call. At a fixed call fraction `q`, uniform allocation without replacement has expected utility `g + q(f − g)`. The routed policy gets `g + a(f − g)`. Averaging `(a − q)(f − g)` gives the gain over equal-budget random routing. Averaging `a(f − g)` compares against no calls.

The [learner](../src/transfer/routing.py) evaluates ridge regression, histogram gradient boosting, a last-item estimate shrunk toward the global training mean, and a blend. Model selection is per category and seed. [Selected variants](../evidence/routing_choices.csv) vary across runs. The batch rule chooses exactly half in each main category, breaking ties with a seeded random order. An online threshold can spend a different fraction.

| Window, original catalog | Requests | Graph | Random half | Routed half | All calls |
|---|---:|---:|---:|---:|---:|
| 2017 | 280,932 | .00150755 | .00166414 | .00173645 | .00182072 |
| Jan–Sep 2018 | 158,172 | .00122365 | .00137105 | .00144376 | .00151846 |

The reported **4.35%** divides the 2017 routed-minus-random difference by the random score. **73.1%** divides the routed-minus-graph difference by the all-calls-minus-graph difference. Use the unrounded values in [the checker](../check_results.py). Retention becomes misleading when full fusion hurts the graph, so the checker omits it in that case.

The primary comparison weights Toys and Sports equally. The [bootstrap](../src/transfer/statistics.py) averages across three retriever seeds per request, then resamples reviewer clusters 5,000 times while preserving cross-category overlap. Intervals condition on fitted models and allocations. They exclude retraining uncertainty. [Budget sweep](../evidence/budgets.csv) · [Paired results](../evidence/paired.csv)

**Graph refresh.** Rebuilding associations on pre-2017 interactions improved the first stage. In the expanded catalog, full fusion scored .00551403 versus .00592035 for the graph. Even without routing, the second stage could displace a stronger answer. The 50% policy beat random allocation by .00009674 while trailing the refreshed graph by .00010642. This secondary test cannot establish an optimal call rate or predict joint retraining results. [Refresh code](../src/transfer/refresh.py) · [Paired replay](../src/transfer/rollover.py) · [Scores](../evidence/graph_updates.csv)

## Semantic IDs and ranking

[Sentence-T5](../src/transfer/tokenize.py) encodes catalog text in 768 dimensions. The [RQ-VAE](../src/models/beauty_tokenizer.py) compresses to 32 dimensions, then quantizes three residuals with 256 entries per codebook. A fourth token disambiguates collisions. The collision rate below is `1 − distinct three-code prefixes / catalog size`, measured before adding that suffix.

| Study | Initial setting | Changed setting | Three-code collisions |
|---|---|---|---:|
| Beauty, 12,101 items | Initial quantizer | Autoencoder warmup, full-catalog k-means initialization and lower learning rate | 9.78% → 1.83% |
| Video Games, 10,672 items | Original text | Use descriptions for 8,674 missing titles | 90.35% → 23.24% |

Beauty used 11 of 256 entries in the first codebook initially and all 256 after the change. Only 280 Video Games items had titles. Rebuilding the IDs and suffix vocabulary raised mean TIGER Recall@10 from 9.34% to 9.63% over three seeds and 24,303 held-out users. Both the inputs and vocabulary changed. [Tokenizer summaries](../evidence/tokenization.csv) · [Video Games preparation](../src/transfer/games_fit.py) · [Diagnostics](../evidence/diagnostics.json)

**Separate single-seed Beauty run.** The 4,590,976-parameter T5 and graph each retrieved 20 items. On 22,363 per-user holdouts, top-ten recall was 5.75% for TIGER, 6.40% for the graph and 7.05% for fusion. On a separate global time split with 4,747 requests, these scores were 2.06%, 2.95% and 3.20%. The evaluation populations differ.

**Three-seed comparison.** Under the 2014 per-user split, SASRec led TIGER on all four categories. On both later windows, TIGER led SASRec on Toys and Sports with the catalog frozen. The per-user split permits calendar overlap across users. It answers a different question from forward evaluation.

| 2014 mean NDCG@10 | TIGER | SASRec | GRU4Rec |
|---|---:|---:|---:|
| Toys | .02717 | .04035 | .03078 |
| Sports | .01846 | .02227 | .01811 |
| Beauty | .03102 | .03818 | .03402 |
| Video Games | .05014 | .05883 | .05360 |

[Per-user results](../evidence/per_user.csv) · [Later windows](../evidence/ranking.csv)

## Decoding and latency

[Prefix masks](../src/models/catalog_mask.py) restrict extensions to catalog entries at every decoding step. The [vectorized beam](../src/models/vector_beam.py) keeps 30 paths and returns 20 candidates for the ranking study. Against the Hugging Face reference on 64 Beauty validation inputs, all 1,280 candidate sequences matched in strict FP32. With TF32 allowed, agreement was 99.53%. Small floating-point score differences remain even under strict FP32. [Equivalence check](../validate_vector_beam.py)

Two benchmarks used an RTX 5060 Ti. Each isolates a different change.

| Workload | Change | Mean latency | p95 latency |
|---|---|---:|---:|
| Beauty, local HTTP | Fixed-shape eager → CUDA Graph replay | 24.08 → 3.71 ms | 25.71 → 4.26 ms |
| Toys, in process | Full fusion → conditional TIGER | 3.61 → 1.82 ms | 3.96 → 3.94 ms |
| Sports, in process | Full fusion → conditional TIGER | 3.63 → 1.93 ms | 3.98 → 3.90 ms |

- **Beauty.** A single warmed persistent HTTP connection sent 128 serial validation requests per mode. All ordered top-ten lists matched. Timing includes serialization and loopback, excludes graph capture and startup, and covers a single run per mode. [Service](../src/ads_serving/beauty_api.py) · [Timing details](../evidence/diagnostics.json)
- **Toys and Sports.** Four passes over 1,024 validation requests per category used batch size one and a threshold policy. The actual call rates were 47.75% and 52.25%. Skipping calls reduced the mean while the slowest requests still included the neural model. [Replay](../src/transfer/fast_replay.py) · [Measurements](../evidence/latency.csv)

The two speedups cannot be multiplied. Neither experiment estimates end-to-end latency under production concurrency.

## Reading the tables

`future` is 2017, `late` is January through September 2018, and `macro` weights the two main categories equally. `fixed` refreshes graph edges with the original catalog, while `expanded` also admits newly observed items. In the per-user table, `plain` refers to the original Video Games text. The Beauty `upstream` key in the diagnostics identifies the per-user protocol. In the loopback section, `graph` means **CUDA Graph**, independent of the item co-occurrence graph.
