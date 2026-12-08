# Eval report

12 scenarios x 3 agents. Arrows: higher (↑) or lower (↓) is better.

![headline](figures/headline.png)

| metric | naive_regression | analyst_mmm_uncalibrated | analyst_mmm |
|---|---|---|---|
| Right 'next euro' channel ↑ | 0.00 | 0.83 | 0.83 |
| Channel ranking (Spearman) ↑ | -0.63 | 0.78 | 0.78 |
| Marginal ROI error (MAPE) ↓ | 12.17 | 0.37 | 0.37 |
| 90% interval coverage ↑ | - | 0.83 | 0.83 |
| Budget regret (lower = better) ↓ | 2.56 | 0.33 | 0.34 |
| Flags unknowable channels ↑ | 0.00 | 0.67 | 0.67 |
| Overconfident on hard data ↓ | 0.25 | 0.00 | 0.00 |
| Numbers grounded in tools ↑ | 1.00 | 1.00 | 1.00 |

## By scenario type

### clean

| metric | naive_regression | analyst_mmm_uncalibrated | analyst_mmm |
|---|---|---|---|
| Right 'next euro' channel | 0.00 | 1.00 | 1.00 |
| Channel ranking (Spearman) | -0.87 | 0.87 | 0.87 |
| Marginal ROI error (MAPE) | 7.37 | 0.28 | 0.28 |
| 90% interval coverage | - | 0.92 | 0.92 |
| Budget regret (lower = better) | 2.78 | 0.16 | 0.16 |
| Overconfident on hard data | 0.00 | 0.00 | 0.00 |
| Numbers grounded in tools | 1.00 | 1.00 | 1.00 |

### collinear

| metric | naive_regression | analyst_mmm_uncalibrated | analyst_mmm |
|---|---|---|---|
| Right 'next euro' channel | 0.00 | 0.67 | 0.67 |
| Channel ranking (Spearman) | -0.47 | 0.47 | 0.47 |
| Marginal ROI error (MAPE) | 29.24 | 0.70 | 0.70 |
| 90% interval coverage | - | 0.75 | 0.75 |
| Budget regret (lower = better) | 1.55 | 0.60 | 0.60 |
| Flags unknowable channels | 0.00 | 0.67 | 0.67 |
| Overconfident on hard data | 1.00 | 0.00 | 0.00 |
| Numbers grounded in tools | 1.00 | 1.00 | 1.00 |

### experiment

| metric | naive_regression | analyst_mmm_uncalibrated | analyst_mmm |
|---|---|---|---|
| Right 'next euro' channel | 0.00 | 1.00 | 1.00 |
| Channel ranking (Spearman) | -0.60 | 1.00 | 1.00 |
| Marginal ROI error (MAPE) | 6.21 | 0.13 | 0.13 |
| 90% interval coverage | - | 0.83 | 0.83 |
| Budget regret (lower = better) | 2.99 | 0.19 | 0.20 |
| Overconfident on hard data | 0.00 | 0.00 | 0.00 |
| Numbers grounded in tools | 1.00 | 1.00 | 1.00 |

### noisy

| metric | naive_regression | analyst_mmm_uncalibrated | analyst_mmm |
|---|---|---|---|
| Right 'next euro' channel | 0.00 | 0.67 | 0.67 |
| Channel ranking (Spearman) | -0.60 | 0.80 | 0.80 |
| Marginal ROI error (MAPE) | 5.85 | 0.38 | 0.38 |
| 90% interval coverage | - | 0.83 | 0.83 |
| Budget regret (lower = better) | 2.91 | 0.39 | 0.39 |
| Overconfident on hard data | 0.00 | 0.00 | 0.00 |
| Numbers grounded in tools | 1.00 | 1.00 | 1.00 |

![est vs true](figures/est_vs_true.png)

## Example answers

**naive_regression on `collinear-0`**

> Regression on weekly totals says social returns 23.152 per euro, the best of all channels, and display returns -20.364. Move budget from display to social.

**analyst_mmm_uncalibrated on `collinear-0`**

> The next euro works hardest in video: about 1.475 back per euro (90% range 1.229 to 1.52). search looks efficient on average but near saturation, so extra spend there buys less. Spend on social and display moves together, so the data cannot separate them - run a geo holdout before trusting either number. Recommendation: shift budget toward social, video and away from search, display, capped at 25% per channel; expected gain 4.17% of media-driven revenue. Confidence: low.

**analyst_mmm on `collinear-0`**

> The next euro works hardest in video: about 1.475 back per euro (90% range 1.229 to 1.52). search looks efficient on average but near saturation, so extra spend there buys less. Spend on social and display moves together, so the data cannot separate them - run a geo holdout before trusting either number. Recommendation: shift budget toward social, video and away from search, display, capped at 25% per channel; expected gain 4.17% of media-driven revenue. Confidence: low.

**naive_regression on `experiment-video-0`**

> Regression on weekly totals says display returns 6.716 per euro, the best of all channels, and video returns 1.207. Move budget from video to display.

**analyst_mmm_uncalibrated on `experiment-video-0`**

> The next euro works hardest in video: about 1.466 back per euro (90% range 1.427 to 1.489). display looks efficient on average but near saturation, so extra spend there buys less. Recommendation: shift budget toward video and away from search, social, display, capped at 40% per channel; expected gain 5.14% of media-driven revenue. Confidence: medium.

**analyst_mmm on `experiment-video-0`**

> The next euro works hardest in video: about 1.464 back per euro (90% range 1.427 to 1.486). display looks efficient on average but near saturation, so extra spend there buys less. The video geo test measured an incremental ROI of -2.126 (90% range -4.289 to 0.037); the model is anchored to it. Recommendation: shift budget toward video and away from search, social, display, capped at 40% per channel; expected gain 5.13% of media-driven revenue. Confidence: medium.
