# Reproduce the ablations

The main package gives the shortest path through the selected transformer. This directory preserves the study scripts used to test the other designs. The staged experiments reuse earlier forecasts and checkpoints so each change has a matched control. Scores in the report are means over the same 13 development windows. [Selected model](../m5_transformer/model.py) · [Ablation score table](../results/ablation-scores.csv)

| Question | Stage | Source |
|---|---|---|
| What does a small encoder learn with a direct Poisson loss? | `encoder` | [Poisson encoder](poisson_encoder.py) |
| How does categorical cross-entropy with a historical 5+ amount compare? | `classes` | [Class targets and training](evaluate_categorical.py) |
| What changes with a causal decoder, cross-attention, or previous-day feedback? | `architectures` | [Attention, masks and rollout](decoder_models.py) |
| May a forecast date attend to later known calendar tokens? | `calendar` | [Mask comparison](evaluate_calendar_mask.py) |
| What happens with wider bins, direct regression, Tweedie loss, or a learned tail? | `outputs` | [Output heads, losses and unit conversion](evaluate_sales_outputs.py) |
| What happens if the learned tail starts at 20? | `threshold` | [Threshold comparison](evaluate_tail_threshold.py) |
| Do four heads help at fixed width 32? | `heads` | [Head-count comparison](evaluate_tail_attention.py) |
| Do matching-weekday or daily tokens help? Does the tail need supervision? | `tokens` | [Input and loss comparison](evaluate_input_and_loss.py) |
| How much can an explicit four-week weekday prior help? | `weekday-prior` | [Exploratory prior](weekday_decoder.py) |

From the repository root, install the dependencies and place the archive at `data/m5.zip` as in the main README. The following commands reproduce the sequence. The first stage computes common scoring weights and observed aggregates after each historical cutoff. The training scripts use the cache only for evaluating completed forecasts.

```bash
python -m experiments prepare
python -m experiments encoder
python -m experiments classes
python -m experiments architectures
python -m experiments calendar
python -m experiments outputs
python -m experiments threshold
python -m experiments heads
python -m experiments tokens
python -m experiments weekday-prior
```

The threshold, head-count and tokenization stages can each run after `outputs`. The optional weekday-prior comparison can run after `architectures`. The selected transformer uses the calendar and historical sales directly. Candidate fits, fold summaries and reusable checkpoints are written into the local experiment results directories. Daily-token attention is the most computationally demanding input comparison.
