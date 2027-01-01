# Reproduction guide

[Overview](../README.md) · [Experiment design](experiments.md) · [Input revisions](../configs/transfer/sources.json)

## What you can verify locally

From the repository root, `python check_results.py` uses only the Python standard library. It checks cohort counts, averages the three retrieval seeds, recomputes the macro scores and random-policy expectation, and checks the supplied paired estimates. `python plot_results.py` regenerates the figure. Both read only aggregate tables. Reconstructing the bootstrap intervals requires the underlying per-request ranks and reviewer clusters.

For the synthetic exercise, use Python 3.12 and [the CPU packages](../requirements.txt). `python demo.py` fits the same signed-gain learner on artificial histories and two constructed neighborhoods, selects a policy on separate calibration data, and allocates 100 of 200 calls. No trained weights or Amazon records are required. The synthetic scores illustrate control flow only. Two optional integration tests need the prepared Amazon cohorts or the pinned upstream SASRec code and PyTorch.

## Research code and attribution

This repository builds on the [TIGER paper](https://arxiv.org/abs/2305.05065) and [SASRec](https://arxiv.org/abs/1808.09781). The work here covers the quantizer training recipe, vectorized constrained decoding, graph retrieval, rank fusion, conditional inference, chronological evaluation and graph refresh experiments.

| Component | Source and use |
|---|---|
| TIGER and RQ-VAE | [XiaoLongtaoo/TIGER](https://github.com/XiaoLongtaoo/TIGER/tree/f1e30af675a8ffec47220f323581e4aed1aabafa), an unofficial MIT implementation. The [model loader](../src/common.py) imports the RQ-VAE and T5 wrapper from a separate checkout. |
| Product embeddings | [Sentence-T5 base](https://huggingface.co/sentence-transformers/sentence-t5-base/tree/fc5d4628481afbbaaacd7af6bb07cf9d3865f781). The [tokenizer](../src/transfer/tokenize.py) verifies the encoder and projection weights. |
| SASRec | [pmixer/SASRec.pytorch](https://github.com/pmixer/SASRec.pytorch/tree/26a8fa880f312c3700f8dcca5512d5854b257f4e), Apache 2.0. The training code uses the upstream model with right-padded prefixes and full-catalog cross-entropy. |
| GRU4Rec | [RecBole](https://github.com/RUCAIBox/RecBole/blob/bd8dac828a07e57b8644cc1aa32aba3bb13a7a1b/recbole/model/sequential_recommender/gru4rec.py), adapted to a standalone PyTorch module with a common full-catalog loss. [Adaptation](../src/transfer/gru.py) and [MIT notice](../src/transfer/RECBole_LICENSE.txt). |

Data come from the [2014 Amazon product data](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) and [2018 Amazon review data](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/). Consult the original sources for access and terms. The corresponding references are McAuley et al., [Image-based Recommendations on Styles and Substitutes](https://arxiv.org/abs/1506.04757), and Ni, Li and McAuley, [Justifying Recommendations using Distantly-Labeled Reviews and Fine-Grained Aspects](https://aclanthology.org/D19-1018/).

## Training from source

These commands document the training workflow. They require external inputs, a CUDA GPU and substantial training time. The measured setup used an RTX 5060 Ti with PyTorch 2.7.1 and CUDA 12.8. The [GPU package list](../requirements-gpu.txt) records the experiment environment. Availability of the pinned builds depends on platform. GPU training and new timing measurements are separate from the CPU checks.

Start from a fresh working directory for each study. Keep `data/`, `models/`, `upstream/`, `checkpoints/` and `results/` local. Generated files include user histories, target arrays, temporary identifiers and trained models. The committed `evidence/` directory contains aggregate summaries. Model selection, graph building and verification read their own generated artifacts under `results/`. Do not substitute the summaries for those artifacts.

### Environment

Use a fresh Python 3.12 environment. Pin the two upstream checkouts before running the model code.

```bash
git clone https://github.com/XiaoLongtaoo/TIGER.git upstream/TIGER
git -C upstream/TIGER checkout --detach f1e30af675a8ffec47220f323581e4aed1aabafa
git clone https://github.com/pmixer/SASRec.pytorch.git upstream/SASRec.pytorch
git -C upstream/SASRec.pytorch checkout --detach 26a8fa880f312c3700f8dcca5512d5854b257f4e
python -m pip install torch==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
```

### Toys, Sports and Beauty

The input command downloads and checks the source archives. To supply already acquired files, see [input locations](../src/transfer/io.py) and run it without `--download`. The tokenization step obtains Sentence-T5 on first use.

```bash
python -m src.transfer.io --download
python -m src.transfer.prepare toys sports beauty
python -m src.transfer.windows toys sports beauty
python -m src.transfer.chronology_audit
python -m src.transfer.tokenize toys sports beauty
python -m src.transfer.graph toys sports beauty
python -m src.transfer.refresh fit
python -m src.transfer.training --smoke --domains toys --seeds 2025
python -m src.transfer.training
python -m src.transfer.gru
python -m src.transfer.smoke
python -m src.transfer.check_replay
python -m src.transfer.check_dense
python -m src.transfer.continuation
python -m src.transfer.development
python -m src.transfer.validate_development
```

Review calibration and model choices first. Seal the local run once before held-out inference. This records the files and decisions used in the new run.

```bash
python -m src.transfer.freeze --seal
python -m src.transfer.freeze
python -m src.transfer.predict heldout
python -m src.transfer.refresh evaluate
python -m src.transfer.evaluate
python -m src.transfer.statistics
python -m src.transfer.rollover
python -m src.transfer.serve
python -m src.transfer.fast_replay --check
python -m src.transfer.fast_replay
python -m src.transfer.protection
python -m src.transfer.verify --full
```

### Video Games follow-up

Use the existing sealed three-category run. This follow-up has separate data windows, tokenizer comparisons and its own selection record.

```bash
python -m src.transfer.games_fit download
python -m src.transfer.games_fit prepare
python -m src.transfer.games_fit tokenize
python -m src.transfer.games_fit tokenize_plain
python -m src.transfer.games_windows
python -m src.transfer.games_fit all
python -m src.transfer.games develop
python -m src.transfer.games seal
python -m src.transfer.games evaluate
python -m src.transfer.games_audit
```

### Single-seed Beauty benchmark

Use a separate checkout and the GPU environment above. The standalone benchmark writes its own configuration and runs a different split from the cross-category study. Run the tokenizer without `--warmstart` in another clean checkout to measure the initial recipe.

```bash
python download_beauty.py
python -m src.data.beauty
python -m src.models.beauty_embeddings
python -m src.models.beauty_tokenizer --epochs 1000 --warmstart
python -m src.data.beauty_global
python -m src.models.beauty_train --run reference
python -m src.models.beauty_train --run reference --protocol global --epochs 75
python validate_vector_beam.py --run reference --matmul highest
python validate_vector_beam.py --run reference --matmul high
```

The second precision check can flag candidate differences. Inspect the agreement rate and do not treat a failed strict check as exact parity. The global split also requires [training-only item counts](../src/data/distributed_features.py). Run the feature step in a separate CPU environment with [its package list](../requirements-features.txt) in the same checkout, then return to the GPU environment.

```bash
python -m src.data.distributed_features
```

Select the fusion policy on validation inputs before evaluating the held-out users. Run inference measurements separately.

```bash
python -m src.evaluation.beauty_itemknn --protocol upstream --split validation
python -m src.evaluation.beauty_itemknn --protocol global --split validation
python -m src.evaluation.beauty_hybrid select
python -m src.models.beauty_train --run reference --evaluate-test
python -m src.models.beauty_train --run reference --protocol global --evaluate-test
python -m src.evaluation.beauty_itemknn --protocol upstream --split test
python -m src.evaluation.beauty_itemknn --protocol global --split test
python -m src.evaluation.beauty_hybrid evaluate
python -m src.evaluation.beauty_serving
python -m src.ads_serving.beauty_api --benchmark
```
