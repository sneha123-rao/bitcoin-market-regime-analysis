# Identifying Bitcoin Market Regimes Using K-Means Clustering and Tree-Based Classifiers


**Tools:** Python, Scikit-learn, XGBoost, yfinance, Pandas, Matplotlib, Seaborn  
**Skills:** Unsupervised Learning, Supervised Classification, PCA, Feature Engineering, Financial ML, Time Series Analysis  
**Data:** 2018–2026 | Daily Bitcoin, S&P 500, Gold, VIX, Crypto Fear & Greed Index


## Summary of Results

* **Bitcoin exhibits distinct, recurring market regimes** (Bottoming, Reversal, Appreciation, Acceleration) that can be systematically identified using unsupervised learning (K-Means clustering).

* **True predictive performance is ~64% (XGBoost)** when using forward-looking labels, significantly above the **25% random baseline**, indicating that market regimes are **partially predictable using current technical and macro signals**.

* **Naïve ML approaches can be misleading** — models trained on K-Means labels achieved **87% accuracy**, but this reflects **label circularity**, not real predictive power. This project explicitly corrects for that using independent labels.

* **Momentum and volatility indicators dominate predictive power**

  * XGBoost: **MACD most important feature**
  * Random Forest: **Bollinger Band width most important**
  * Raw returns contribute the least → **market structure matters more than price changes alone**

* **Bitcoin behaves like a risk asset during downturns**

  * Highest BTC–S&P 500 correlation (0.33) in **Reversal regimes**
  * Near-zero correlation in **Acceleration phases**, indicating **decoupling during strong bull runs**

* **Market regime distribution is asymmetric**

  * ~73% of time spent in **Bottoming + Appreciation phases**
  * Extreme regimes (Reversal, Acceleration) are **rare but high-impact**

* **XGBoost consistently outperforms Random Forest**, highlighting the effectiveness of **boosting methods for financial time-series classification**

---


## Research Objective

Bitcoin prices evolve through persistent, probabilistically determined market regimes rather than purely random fluctuations. This study investigates whether machine learning methods can effectively **identify and predict Bitcoin market regimes**, framed within the four-phase market cycle proposed by Fidelity Digital Assets (2024):

| Regime | Return Profile | Volatility Profile |
|---|---|---|
| **Bottoming** | Low / Near-zero | Low |
| **Reversal** | Most Negative | Highest |
| **Appreciation** | Moderate Positive | Contained |
| **Acceleration** | Highest | Elevated |

---

## Data Source

- **Source:** Yahoo Finance API (yfinance), Alternative.me (Crypto Fear & Greed Index)
- **Sample Period:** January 2018 – January 2026 (~3,286 daily observations)
- **Variables:**
  - Bitcoin daily returns, 7-day and 30-day returns
  - 7-day and 30-day rolling volatility
  - RSI (14-day), MACD, MACD signal, Bollinger Band width
  - Bitcoin-S&P 500 rolling correlation
  - VIX (CBOE Volatility Index)
  - Crypto Fear & Greed Index

---

##  Methodology

### 1. Feature Engineering
Constructed 11 features from raw price data including technical indicators (RSI, MACD, Bollinger Bands), volatility measures, and macro-financial variables (VIX, Bitcoin-SPX correlation).

### 2. Dimensionality Reduction — PCA
Applied Principal Component Analysis to address multicollinearity. **5 principal components** retained, explaining **80% of total variance**:
- PC1 — Trend & momentum (MACD, RSI)
- PC2 — Volatility dynamics (rolling volatility, Bollinger Band width)
- PC3 — Short-term return behaviour
- PC4 — Macro market linkage (BTC-SPX correlation, VIX)

### 3. Unsupervised Regime Identification — K-Means Clustering
K-Means applied to PCA components to identify 4 Bitcoin market regimes without labeled data.

### 4. Two Supervised Classification Approaches

**Approach 1 — K-Means Derived Labels**
Random Forest and XGBoost trained on K-Means regime labels. High accuracy expected due to circular relationship between features and labels.

**Approach 2 — Independent Forward-Looking Labels**
Regime labels defined independently using **30-day forward Sharpe ratio** with quantile-based binning. Genuinely predictive task with no circularity — tests whether current features contain forward-looking signal.

---

##  Key Results

### Cluster Profiles (K-Means)

| Cluster | Regime | Return | Volatility | RSI | MACD | BTC-SPX Corr |
|---|---|---|---|---|---|---|
| 0 | **Reversal** | -0.010 | 0.045 | 36.3 | -1245 | 0.330 |
| 1 | **Appreciation** | +0.004 | 0.030 | 69.2 | +2480 | 0.226 |
| 2 | **Bottoming** | -0.001 | 0.026 | 48.6 | -76 | 0.214 |
| 3 | **Acceleration** | +0.019 | 0.043 | 70.7 | +478 | -0.003 |

### Classification Accuracy

| Model | Approach 1 (K-Means Labels) | Approach 2 (Independent Labels) |
|---|---|---|
| **Random Forest** | 82.14% | 46.28% |
| **XGBoost** | 87.27% | 64.05% |
| Random Baseline | 25% | 25% |

### Key Finding — Approach 1 vs Approach 2

The stark accuracy drop from Approach 1 to Approach 2 reveals a critical methodological insight:

> *"High accuracy in Approach 1 (87%) reflects the circular relationship between K-Means features and labels — the models are replicating clustering boundaries rather than discovering independent predictive power. Approach 2's accuracy (64% XGBoost) reflects genuine forward-looking predictive ability, still meaningfully above the 25% random baseline, suggesting current features contain a non-trivial forward-looking signal for Bitcoin regime prediction."*

---

## Key Insights

**1. Bitcoin-SPX Correlation Across Regimes**
- **Reversal phase:** Highest correlation (0.33) — Bitcoin behaves most like a risk asset during selloffs
- **Acceleration phase:** Near-zero correlation (-0.003) — Bitcoin decouples from equity markets during parabolic bull phases

**2. Feature Importance**
- Volatility-based and momentum indicators dominate regime classification in both models
- Random Forest: Bollinger Band width = most important feature
- XGBoost: MACD = most important feature
- Bitcoin returns = least important feature — **technical indicators drive regime prediction more than returns themselves**

**3. XGBoost Consistently Outperforms Random Forest**
- Confirms superiority of gradient boosting (sequential error correction) over bagging (parallel trees) for structured financial tabular data

**4. Regime Distribution**
- Bottoming: 38% of observations — most prevalent phase
- Appreciation: 35%
- Reversal: 11%
- Acceleration: 11% — Bitcoin spends more time in transitional phases than extreme regimes

---

## Project Structure

```
bitcoin-market-regime-analysis/
│
├── bitcoin_regime_analysis.ipynb    # Full analysis notebook
├── README.md                        # Project documentation
├── bitcoin_price_regimes.png        # Price series with regime labels
├── pca_heatmap.png                  # PCA feature loadings heatmap
├── explained_variance.png           # Scree plot and cumulative variance
├── feature_importance_approach1.png # RF vs XGBoost feature importance (Approach 1)
├── feature_importance_approach2.png # RF vs XGBoost feature importance (Approach 2)
└── confusion_matrices.png           # Classification confusion matrices
```

---

##  How to Run

```python
# Install required packages
pip install pandas numpy scikit-learn xgboost yfinance matplotlib seaborn

# Open and run the notebook
jupyter notebook bitcoin_regime_analysis.ipynb
```

---

##  Skills Demonstrated

- **Unsupervised learning** — K-Means clustering for regime identification
- **Dimensionality reduction** — PCA with variance threshold selection
- **Supervised classification** — Random Forest and XGBoost with full evaluation
- **Feature engineering** — Technical indicators (RSI, MACD, Bollinger Bands), rolling statistics
- **Model evaluation** — Accuracy, precision, recall, F1, confusion matrices, feature importance
- **Financial ML** — Applying ML to cryptocurrency market analysis
- **Methodological rigor** — Two-approach framework addressing label circularity
- **Research communication** — Translating complex ML findings into actionable insights

---

## References

- Fidelity Digital Assets (2024). Bitcoin Market Cycle Framework.
- Yahoo Finance API (yfinance)

---