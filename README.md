# When should a recommender call a generative retriever?

An item graph can rank products cheaply. A second retriever, TIGER, can recover an item the graph missed or push a good result out of the top ten. **If only half the requests can use TIGER, which half should get it?**

On 280,932 offline Amazon Toys and Sports requests from 2017, a learned router beat random allocation by **4.35% in NDCG@10** at the same 50% call rate. It retained **73.1% of the gain** from calling TIGER on every request. Both results use the original 2014 graph.

**Updating the graph changed the decision.** The router still picked better requests than random, yet using the updated graph alone ranked items better. Two decisions matter here. Which requests benefit most, and how many calls are worth making?

![Learned routing beats random allocation in all three settings. Its advantage over the graph alone turns negative after the graph is updated.](evidence/routing.svg)

## What changed?

| 2017 NDCG@10 | Graph only | Random 50% | Routed 50% | Always fuse |
|---|---:|---:|---:|---:|
| Original graph | .00150755 | .00166414 | **.00173645** | .00182072 |
| Updated associations, original catalog | .00485812 | .00472175 | **.00478138** | .00458538 |
| Updated associations, expanded catalog | .00592035 | .00571719 | **.00581393** | .00551403 |

The original comparison gives an absolute gain of **0.00007231** over random routing (95% paired interval 0.00005086 to 0.00009497). Scores are small because 85.06% of targets were outside the original catalog. They count as misses. Scores are averaged over three seeds and then equally across the two categories.

The update uses interactions through 2016. It keeps TIGER, the fusion weights and the router fixed, then recomputes graph features on the same requests. This isolates how the frozen pipeline reacts to the new graph. The effect of retraining both retrievers remains open.

[Aggregate scores](evidence/ranking.csv) · [Paired estimates](evidence/paired.csv) · [Graph updates](evidence/graph_updates.csv) · [Evaluation protocol](docs/experiments.md)

## How the router learns

1. **Retrieve.** The [item graph](src/transfer/graph.py) retrieves candidates for every request. When called, TIGER generates four-token semantic IDs with [catalog-constrained beam search](src/models/vector_beam.py).
2. **Measure the effect of a call.** During training, [fuse](src/evaluation/beauty_hybrid.py) the two top-20 lists using weighted reciprocal ranks. The label is the change in the held-out item’s discounted rank at ten. Moving from eighth to a miss produces a negative label.
3. **Allocate the budget.** [Predict the gain](src/transfer/routing.py) using only history and graph information available before generation. In each offline category batch, take the highest-scoring half. A [separate replay](src/transfer/fast_replay.py) uses a fixed threshold and measures actual inference time.

## Run on CPU

```bash
python check_results.py
```

The standard-library check rebuilds both comparisons from published summaries. To fit the router on synthetic histories and inspect its decisions, use Python 3.12 in a clean environment.

```bash
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests
```

The demo uses simulated second-stage lists. The study used trained retrievers. [Training instructions and sources](docs/training.md) cover the GPU experiments and external dependencies.

## Further results

- **[Semantic IDs and ranking](docs/experiments.md#semantic-ids-and-ranking).** On Beauty, warm-starting the RQ-VAE activated all 256 first-stage codes, up from 11. Three-code collisions fell from 9.78% to 1.83%. The study also compares TIGER with SASRec and GRU4Rec over time.
- **[Decoding and latency](docs/experiments.md#decoding-and-latency).** CUDA Graph replay reduced local HTTP p95 from 25.71 to 4.26 ms on 128 warmed, serial Beauty requests. Conditional routing reduced mean latency in a different experiment, with little change in p95.

These are offline next-rating and single-GPU measurements. The study did not measure live clicks, purchases or revenue.
