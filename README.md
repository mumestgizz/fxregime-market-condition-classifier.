# FXRegime: Forex Market Condition Classification

A Data Mining project that classifies the daily EUR/USD market into three conditions, **Trending Up**, **Trending Down** or **Ranging**, and presents the result in a small dashboard.

Course project for *Data Mining* (Project-Based Learning, "Data Mining Product Innovation Showcase"), Information Systems, Universitas Alma Ata Yogyakarta.

> **Disclaimer:** this is an educational project. It is not financial advice and must not be used as the sole basis for trading decisions.

## Project status

| Meeting | Stage | Status |
| --- | --- | --- |
| 9 | Project initiation and problem formulation | Done (proposal and progress report in `docs/`) |
| 10 | Data understanding and preparation | Notebook ready, results to be added |
| 11 | Model development and evaluation | Planned |
| 12 | Product design and prototype | Planned |
| 13 | Integration and testing | Planned |
| 14 | Article, poster, pitch deck | Planned |
| 15 | Showcase | Planned |

## Problem

Forex prices move in different phases: sometimes in a clear trend, sometimes sideways. Beginners find it hard to tell which phase the market is in, and judging it by eye is subjective. This project builds a classifier that labels the market condition from past price data, and measures honestly how well that can be done.

**Research questions**

1. How can market-condition labels be defined from historical prices without data leakage?
2. How well do classification algorithms predict the next period's condition compared with a simple baseline?
3. Which technical indicators influence the classification most?
4. How can the best model be integrated into an easy-to-use dashboard?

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

Notes:

- Volume is always 0 for forex data from this source and is dropped.
- Open prices are less reliable than Close in this data (for example, some days have Open equal to High), so features are built mainly from Close, with High and Low used for volatility measures.
- The raw data has quality problems that the Meeting 10 notebook handles: five rows in 2008 with prices that spike far from the days around them and reverse the next day (suspected misdated rows from the source), one invalid daily Low in 2012, and about three weeks of missing data in August 2008.
- Check Yahoo Finance's terms of use before redistributing the raw data. If in doubt, do not commit `data/` and let the notebook download it.

## Method

**Features (17, computed only from data up to day t):** log returns over 1, 5, 10 and 20 days; rolling volatility (10 and 20 days) and their ratio; ATR(14); daily high-low range; distance to SMA20 and SMA50 and the SMA20/SMA50 gap; MACD and MACD histogram; RSI(14); Bollinger Band width and position.

**Label (forward-looking):**

```
fwd_ret   = log( Close[t+H] / Close[t] )
threshold = K * vol_20[t] * sqrt(H)

fwd_ret >  threshold  ->  Trending Up
fwd_ret < -threshold  ->  Trending Down
otherwise             ->  Ranging
```

Defaults are `H = 5` days and `K = 0.5`. `K` is chosen by looking at class balance on the **training data only**.

**Validation:** the data is split chronologically, never randomly (oldest 80% for training, newest 20% for testing). The last `H` training rows are dropped as an embargo so training labels cannot see the test period. Model selection uses `TimeSeriesSplit` with a gap of `H`. A leakage test in the notebook recomputes features using only past data and checks that they match.

**Models (Meeting 11):**

- Random Forest (main model)
- Decision Tree (interpretable comparison)
- Logistic Regression (linear comparison)
- Majority-class baseline

**Metrics:** macro F1-score, per-class recall, accuracy and confusion matrix.

## Results

_To be added after Meeting 11, using the actual experiment outputs._

## Repository structure

```
.
├── README.md
├── requirements.txt
├── docs/                 proposal and weekly progress reports
├── data/
│   ├── raw/              eurusd_daily.csv
│   └── processed/        eurusd_clean.csv, eurusd_features_labeled.csv, train.csv, test.csv
├── notebooks/            P10 preprocessing, P11 modeling (planned)
├── app/                  Streamlit dashboard (planned)
└── reports/              article, poster, pitch deck (planned)
```

## How to run

**In Google Colab (recommended)**

1. Open the notebook in `notebooks/` in Colab.
2. Upload `eurusd_daily.csv` to the Colab Files panel (optional; if missing, the notebook downloads the data).
3. Choose Runtime, then Run all.
4. Download the generated CSV files from the Files panel.

**Locally**

```bash
git clone https://github.com/<username>/<repository>.git
cd <repository>
pip install -r requirements.txt
jupyter notebook
```

**Dashboard (planned for Meeting 12-13)**

```bash
streamlit run app/app.py
```

## Team

| Name | Student ID | Role |
| --- | --- | --- |
| Pangestu | 243100413 | team lead and modelling |
| Kharisma | 243100410 | data and features |
| Abdul, Gamblang | 243100424, 243100407 | prototype |
| Arfah, Ahnaf | 243100425, 243100414 | documentation |

Lecturer: Raden Nur Rachman Dzakiyullah, S.Kom., M.Sc., Ph.D.

## Credits and references

- Price data: Yahoo Finance, accessed through `yfinance`
- Libraries: pandas, NumPy, scikit-learn, Matplotlib, Streamlit
- Generative AI was used as an assistive tool, as permitted in the course brief. The group is responsible for the validity of all results and content.

## License

["For educational use only".]
