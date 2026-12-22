# FXRegime: forex market condition classification

FXRegime labels each trading day of EUR/USD as Trending Up, Trending Down or Ranging, using indicators computed from past prices, and measures how well that can be done. It is a project for the Data Mining course (project-based learning, "Data Mining Product Innovation Showcase") in Information Systems at Universitas Alma Ata Yogyakarta.

This is an educational project and not financial advice.

## Status

| Meeting | Stage | Status |
| --- | --- | --- |
| 9 | Project initiation and problem formulation | Done (proposal and progress report in `docs/`) |
| 10 | Data understanding and preparation | Done (notebook, cleaned data, report) |
| 11 | Model development and evaluation | Done (see Results) |
| 12 | Product design and prototype | Done (Streamlit prototype in `app/`) |
| 13 | Integration and testing | Planned |
| 14 | Article, poster, pitch deck | Planned |
| 15 | Showcase | Planned |

## Problem

Forex prices sometimes move in a clear trend and sometimes drift sideways. Beginners find it hard to tell which one is happening, and judging it by eye is subjective. This project defines the market condition from the price movement over the next five days, then trains classifiers on indicators that use only past prices.

The research questions are:

1. How can condition labels be defined from historical prices without data leakage?
2. How well do classification algorithms predict the next period's condition compared with simple baselines?
3. Which indicators matter most?
4. Can the best model be put into a dashboard that is easy to use?

## Dataset

| Item | Detail |
| --- | --- |
| Source | Yahoo Finance, EUR/USD, ticker `EURUSD=X` |
| Access method | Python library [`yfinance`](https://pypi.org/project/yfinance/) |
| Frequency | Daily |
| Period | 2005-01-03 to 2026-11-27 |
| Raw size | 5,682 rows, 5 columns (Open, High, Low, Close, Volume) |
| Accessed | 30 November 2026 |
| Link | https://finance.yahoo.com/quote/EURUSD%3DX/history |

The raw data has several problems, which the Meeting 10 notebook handles. Volume is 0 on every row, so it is dropped. Open is unreliable (119 rows have Open equal to High, and 260 rows have Open equal to the previous Close), so features are built mostly from Close. Five rows in 2008 jump 5 to 16% in one day and reverse the next day. Their price level matches August 2008, which is missing from the data (about three weeks), so they are probably misdated rows from the source. We have not checked this against a second source. One daily Low in 2012 is 0.7606 when the price was about 1.31. These rows are removed or repaired with fixed rules, and the cleaned data has 5,677 rows.

Check Yahoo Finance's terms of use before redistributing the raw data. If you are unsure, do not commit `data/` and let the notebook download it.

## Method

There are 17 features, all computed from data up to day t: log returns over 1, 5, 10 and 20 days, rolling volatility over 10 and 20 days and their ratio, ATR(14), the daily high-low range, the distance to SMA20 and SMA50 and the gap between them, MACD and its histogram, RSI(14), and the width and position of the Bollinger Bands.

The label looks five days ahead:

```
fwd_ret   = log( Close[t+H] / Close[t] )
threshold = K * vol_20[t] * sqrt(H)

fwd_ret >  threshold  ->  Trending Up
fwd_ret < -threshold  ->  Trending Down
otherwise             ->  Ranging
```

H is 5 days and K is 0.5. K was picked by looking at class balance on the training data only (about 31% Down, 38% Ranging, 31% Up).

The data is split by time, never at random. The oldest 80% (4,488 rows, 2005-03-28 to 2022-07-25) is for training and the newest (1,119 rows, 2022-08-02 to 2026-11-20) is for testing. Five rows between the two are dropped, because the label of a training day looks five days ahead and would otherwise overlap the test period. Model selection uses `TimeSeriesSplit` with the same five-day gap. A test in the notebook recomputes features using only past data and checks that they match.

Three models are compared: Random Forest, Decision Tree and Logistic Regression. Two baselines go with them: always guessing the most common class, and guessing at random in proportion to the training classes. The metrics are accuracy, macro F1, balanced accuracy, per-class precision and recall, the confusion matrix, and ROC-AUC per class. Confidence intervals come from a block bootstrap with 10-day blocks.

## Results

The test set was used once. Models and hyperparameters were chosen with cross-validation on the training data.

| Model | Accuracy | Macro F1 | Balanced accuracy |
| --- | --- | --- | --- |
| Baseline: most common class (Ranging) | 0.402 | 0.191 | 0.333 |
| Baseline: random guess by class share | 0.360 | 0.354 | 0.354 |
| Logistic Regression | 0.385 | 0.339 | 0.356 |
| Decision Tree | 0.328 | 0.329 | 0.333 |
| Random Forest | 0.386 | 0.346 | 0.358 |

On the three-class task, no model beats the baselines. The Random Forest macro F1 is 0.346 against 0.354 for random guessing, and the 95% interval for the difference is -0.058 to +0.039, so the two cannot be told apart. The Decision Tree's accuracy is lower than the most-common-class baseline, and the interval for the difference (-0.127 to -0.013) excludes zero.

ROC-AUC per class for the Random Forest, where 0.5 is chance: Trending Down 0.533 (95% CI 0.467 to 0.596), Ranging 0.591 (0.548 to 0.638) and Trending Up 0.460 (0.405 to 0.517). Only Ranging is reliably above chance.

An extra experiment, run after seeing these results, merges Up and Down into one Trending class. The Random Forest reaches an AUC of about 0.58, but its accuracy is the same as the baseline (0.601 against 0.598). The signal for whether the next five days will move a lot or a little is weak but real, and it fits the volatility clustering seen in the EDA. The direction of the move cannot be predicted from these features. The most important features are the volatility ones (`vol_20`, `vol_10`, `atr_14`, `bb_width`).

The results are limited to one currency pair and one test period. The Random Forest beats the most-common-class baseline in 2 of the 5 test years.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── docs/                 proposal and weekly progress reports
├── data/
│   ├── raw/              eurusd_daily.csv
│   └── processed/        eurusd_clean.csv, eurusd_features_labeled.csv, train.csv, test.csv
├── notebooks/            P10 preprocessing, P11 modeling
├── models/               fxregime_models.joblib, fxregime_meta.json, model_comparison.csv
├── app/                  Streamlit dashboard (app.py)
└── reports/              article, poster, pitch deck (planned)
```

## How to run

In Google Colab, open a notebook from `notebooks/`, upload `eurusd_daily.csv` to the Files panel (optional, the P10 notebook downloads the data if it is missing), choose Runtime, then Run all, and download the CSV files it creates. The P11 notebook needs `train.csv` and `test.csv` from P10.

To run it locally:

```bash
git clone https://github.com/<username>/<repository>.git
cd <repository>
pip install -r requirements.txt
jupyter notebook
```

The dashboard has three pages (market condition, Ranging or Trending, model performance). Put the cleaned data, `train.csv` and `test.csv` in `data/processed/` and the model files in `models/`, then run from the repository root:

```bash
streamlit run app/app.py
```

## Team

| Name | Student ID | Role |
| --- | --- | --- |
| Pangestu | 243100 | Ketua |
| Abdul | 243100424 | anggota|
| Kharisma | 243100 | anggota |
| Gamblang | 243100 | anggota |
| Arfah | [243100 | anggota |
| Ahnaf] | 243100 | anggota |

Lecturer: Raden Nur Rachman Dzakiyullah, S.Kom., M.Sc., Ph.D.

## Credits

Price data comes from Yahoo Finance through `yfinance`. The code uses pandas, NumPy, scikit-learn, Matplotlib and Streamlit. Generative AI was used as an assistive tool, as the course brief allows, and the group is responsible for the results and content.

## License

["for educational use only"]
