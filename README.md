# A transformer from scratch for M5 retail sales

How many units of one product will one store sell on each of the next 28 days? This repository builds a small, shared PyTorch transformer for all 30,490 Walmart item–store series in the M5 dataset. Its encoder reads a year of sales. Its decoder uses the calendar to ask which historical weeks matter for each future date.

The transformer beat the four-week weekday average on the 13-window development mean. The weekday average won the subsequent public window. Lower WRMSSE is better. [Interactive report and graphs](https://m5-retail-transformer-study.rahulmeena155.chatgpt.site) · [M5 competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy)

| Evaluation | Weekly transformer | Four-week weekday average |
|---|---:|---:|
| 13 development windows, Apr 27, 2015 – Apr 24, 2016 | **0.80624** | 0.81637 |
| Public window, Apr 25 – May 22, 2016, scored locally | 0.78252 | **0.75242** |

## Follow one forecast through the code

1. **Build the example.** For `HOBBIES_1_001` at `CA_1`, put yourself at the end of Sunday, January 4, 2015. The loader returns 364 historical daily counts, 392 calendar rows and, for a training example, 28 separate targets. The four preceding Mondays sold **1, 0, 0, 1**. The weekday baseline predicts **0.5 units** for Monday, January 5. The observed count that Monday was zero. [Data loader and baseline](m5_transformer/data.py) · [Executable walkthrough](walkthrough.py)
2. **Turn days into tokens.** Project each day's `log1p(units)` to 32 numbers. Add embeddings for its weekday, up to two named events and the state's SNAP benefit calendar flag. Keep the seven day vectors in order, flatten them to 224 numbers, and learn a 224 → 32 projection. A learned week position tells the encoder how far back the week occurred. There are 52 history tokens. Each of the 28 future date tokens gets calendar features, a lead embedding and a future-type embedding. [CalendarTokenizer](m5_transformer/model.py)
3. **Ask a different question for each date.** One encoder block mixes the 52 weeks using self-attention. One decoder block first mixes the 28 known dates, then uses those dates as queries and the encoded weeks as keys and values. Two heads each work with 16 features. Each block uses pre-layer normalization, residual connections and a 32 → 64 → 32 GELU MLP. The decoder predicts all 28 days in one pass. For example, December 24 can attend to Christmas on December 25 because the holiday date is already known. Future sales appear only in the targets. [Attention and encoder–decoder](m5_transformer/model.py)
4. **Convert seven outputs into expected units.** For each date, six logits describe the probabilities of selling 0, 1, 2, 3, 4 or 5+ units. The seventh output gives the expected **excess above five** on a 5+ day after a softplus transform. Cross-entropy trains the six probabilities. On a day with 12 sales, the class target is 5+ and the conditional Poisson excess target is 7. On a day with two sales, only the class loss contributes. The tail loss is averaged over all item–store days, so its contribution reflects how often the tail occurs. [Loss and expected-unit calculation](m5_transformer/loss.py)
5. **Fit, freeze, score.** Sample four historical forecast origins for every series, one from each quarter of eligible weekly origins. All 28 training targets end by the fold cutoff. Each fit sees 121,960 examples in 953 AdamW steps with batch size 128, learning rate 0.001 and gradient norm cap 1.0. Forecasts are saved before the scoring code fetches evaluation targets. [Training loop](m5_transformer/training.py) · [Evaluation entry point](evaluate.py) · [WRMSSE](m5_transformer/metrics.py)

| Tensor for one training example | Shape |
|---|---|
| Observed units and known calendar | `[364]` and `[392, 4]` |
| Historical weeks and future dates after tokenization | `[52, 32]` and `[28, 32]` |
| Cross-attention weights | `[2, 28, 52]` — one distribution over 52 weeks per head per forecast date |
| Decoder readout, target counts, forecast | `[28, 7]`, `[28]`, `[28]` |

The selected model has **32,839 trainable parameters**. Item and store identifiers select the series. The network shares its weights across the catalog and receives the series' sales and state-specific calendar as inputs.

## Run the walkthrough

The commands below use Python 3.12. The archive is the Nixtla distribution of M5, which includes the public labels and scoring weights under the filenames used by this loader. [Dataset source](https://github.com/Nixtla/m5-forecasts/tree/main/datasets)

```bash
git clone https://github.com/rahulmeena/m5-transformer-from-scratch.git
cd m5-transformer-from-scratch
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
curl -fL https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip -o data/m5.zip
python walkthrough.py
```

The walkthrough first prints the January example. It then uses the fitted checkpoint at its own cutoff, April 24, 2016, for the **same item and store**. For April 25 it assigns about 41% probability to zero sales and 1.55% to the 5+ class. Conditional on reaching 5+, it expects 5.65 units. Weighting each possible outcome by its probability gives **1.018 expected units**. Actual sales that day were zero.

## Reproduce the scores

```bash
# Fastest check: score the saved public checkpoint on CPU.
python evaluate.py --split public --checkpoint

# Refit from the study's untrained seed-7 weights, then score.
python evaluate.py --split public --device mps
python evaluate.py --split development --device mps

# Check date boundaries, tensor shapes, baseline arithmetic and tail gradients.
python -m unittest discover -s tests -v
```

Use `--device cpu` for a CPU or `--device cuda` for a CUDA installation. Use `--data /path/to/m5.zip` if the archive is elsewhere. Each run writes forecasts and a score file under `runs/`. The archive used here has SHA-256 `cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774`.

There are two small checkpoints. `seed7-initial.pt` holds **random, untrained weights** shared by the matched study runs. It preserves the original initialization across the code reorganization. Every refit starts from that state and creates a new optimizer. `public-fitted.pt` holds the model trained through April 24, 2016 and is used only by the public replay. Small differences in floating-point arithmetic across devices can affect later decimals.

## What the experiments showed

The main output-design finding was that **how much sells on a 5+ day matters**. Those days accounted for 5.86% of the 47.2 million item–store days observed through April 26, 2015, and 60.29% of the units sold. Assigning the 5+ category a series-specific historical average scored **0.84234**. Learning its conditional quantity for each forecast date scored **0.80624**, a 4.3% reduction in development WRMSSE. Using the quantity output without supervising it scored **1.55460**.

![Historical versus learned 5+ quantity, with squared forecast error grouped by actual daily sales](results/sales_output_errors.png)

Orange uses the historical 5+ amount. Teal uses the learned amount. Farther left means less squared error in that sales band. The learned amount reduced error for days with 11–50 units and increased it for the rare days selling 101 or more.

We compared encoder-only, decoder-only and encoder–decoder models, direct and feedback decoding, causal and full calendar attention, alternative output distributions, two versus four heads, and three ways to tokenize the same 364 days. With the selected loss, weekly tokens scored **0.80624**, four matching weekdays per token **0.84551**, and one day per token **0.89049**. Scores come from staged comparisons under one seed. Architecture comparisons used the output head documented for their stage. [Original experiment code and run order](experiments/README.md) · [All ablation scores](results/ablation-scores.csv)

![Tokenization comparison across the thirteen development windows](results/validation_by_window.png)

WRMSSE aggregates errors across 42,840 series at 12 levels of the retail hierarchy. Each series' forecast error is scaled using its historical day-to-day variation. Dollar sales over the previous 28 days set weights within each level. Each level contributes equally to the score, and each of the 13 windows contributes equally to the development mean. This study reports a local public-window evaluation. [Window-level results](results/development-windows.csv)
