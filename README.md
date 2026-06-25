# Bitcoin Price Forecasting & Algorithmic Trading Strategy

A machine learning project that goes beyond forecasting — it builds an end-to-end pipeline from raw OHLCV data to a backtested trading strategy with real risk management.

Most crypto forecasting projects stop at "my model got X% accuracy." This one asks the harder question: *does that accuracy translate to money?* The answer, at least on this dataset, is honestly no — and the analysis explains why.

---

## What This Project Actually Does

The pipeline has two distinct layers:

**Layer 1 — Forecasting**  
Eight models trained to predict Bitcoin's 7-day forward return: Linear Regression, Logistic Regression, Random Forest (regressor + classifier), XGBoost (regressor + classifier), ARIMA, and K-Means for market regime detection.

**Layer 2 — Trading Strategy & Backtest**  
The two best classifiers (Random Forest + XGBoost) are wired into a walk-forward signal generator with multi-model confirmation, a regime filter, stop-loss/take-profit rules, transaction costs, a max-drawdown circuit breaker, and a full equity curve compared against buy-and-hold.

---

## Dataset

`bitcoin_dataset.csv` — 4,280 daily OHLCV records (Date, Open, High, Low, Close, Adj Close, Volume), sourced from Yahoo Finance. Coverage starts September 2014.

---

## Feature Engineering

Built on top of raw price/volume:

| Feature | Description |
|---|---|
| `Return_1/3/7/30` | Pct change over 1, 3, 7, 30 days |
| `MA5/20/50/200` | Rolling close averages |
| `Volatility_7/30` | Rolling std of daily returns |
| `Daily_Range` | High − Low |
| `Volume_Change` | Day-over-day volume pct change |
| `Future_Return_7` | Target: 7-day forward return |
| `Direction` | Binary: was the 7-day return positive? |

---

## Models

### Regression (predict 7-day return magnitude)
- Linear Regression → evaluated on R², MAE
- Random Forest Regressor (300 trees, max depth 10)
- XGBoost Regressor (500 estimators, LR 0.05)

### Classification (predict direction: up or down)
- Logistic Regression → evaluated on accuracy
- Random Forest Classifier (300 trees, max depth 10)
- XGBoost Classifier (500 estimators, LR 0.05)

### Time Series
- ARIMA(5,1,0) — 30-day price forecast

### Unsupervised
- K-Means (3 clusters) on `[Return_7, Volatility_30]` — market regime detection

---

## Walk-Forward Validation & Trading Strategy

Single train/test splits overstate model confidence on non-stationary price data. The strategy uses `TimeSeriesSplit` (5 folds), refitting both classifiers and the regime model on each expanding training window. Every prediction in the backtest is genuinely out-of-sample.

**Signal generation rules (all three must hold):**
1. Random Forest `proba_up > 0.55`
2. XGBoost `proba_up > 0.55`
3. Current regime historically outperformed its fold's average forward return

**Risk management:**
- Stop-loss at −5% intraday
- Take-profit at +10% intraday
- 5 bps transaction cost on entry and exit
- Max drawdown circuit breaker at −25% (halts new trades)
- No overlapping positions

**Performance metrics reported:**
Sharpe ratio, Sortino ratio, max drawdown, win rate, profit factor, total return vs. buy-and-hold equity curve (log scale).

---

## Honest Results

Buy-and-hold outperforms the strategy on this dataset — which is not a surprise. A conservative, confirmation-gated signal sits in cash through most of a trending bull market. A sub-1 profit factor on this particular signal configuration means the edge isn't there yet.

What the project *does* demonstrate is the correct framework for evaluating whether ML signals translate to trading value: walk-forward splits, real transaction costs, intraday stop/target checking, and metrics that actually matter for capital allocation.

---

## Stack

```
pandas · numpy · scikit-learn · xgboost · statsmodels · matplotlib · seaborn
```

---

## Structure

```
bitcoin_dataset.csv     — raw daily OHLCV data
BITCOIN.ipynb           — full pipeline: cleaning → features → models → backtest
```

---

## What's Missing (by design)

These are known gaps, not oversights:

- **Slippage** — the backtest uses a fixed cost assumption, not actual fill-price impact
- **Position sizing** — all capital goes into every trade; Kelly or volatility-scaled sizing would change both returns and drawdowns
- **Short side** — only long trades are modeled
- **Hyperparameter optimization** — stop-loss/take-profit/threshold values are starting points, not optimized (doing so on the same backtest data would overfit)
- **No baseline comparison** — a simple MA crossover as a dumb benchmark is the obvious next step

---

*This is a technical project. Nothing here is investment advice.*
