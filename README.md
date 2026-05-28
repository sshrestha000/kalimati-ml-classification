# Kalimati Price Classification — Machine Learning

Classifying vegetable prices from Kathmandu's Kalimati market as **Low / Medium / High**
using Logistic Regression, Decision Tree, and Random Forest Classifier.
Built on 96,480 daily price records across 133 commodities (January 2021 – September 2023).

## Results

| Model | Accuracy |
|-------|----------|
| Logistic Regression | 43.1% |
| Decision Tree | 61.2% |
| **Random Forest** | **65.8%** |

Random Forest achieves the best accuracy across all three price categories.

## Key Findings

- **Commodity type is the strongest predictor** (44% feature importance) — which vegetable it is matters most for price classification
- **Per-commodity labeling** — Low/Medium/High thresholds calculated per commodity using 33rd and 66th percentiles, so "High" means high relative to that vegetable's own price history
- **Time-based split** — trained on 2021-2022, tested on 2023 to prevent data leakage
- **Cross-validation** — 5-fold CV confirms model generalization

## Project Structure

```
kalimati-ml-classification/
├── price_classification.py    # Main ML script
├── README.md
└── .gitignore
```

## Tech Stack

- **Python** — core language
- **Pandas + NumPy** — data processing
- **Scikit-learn** — LogisticRegression, DecisionTreeClassifier, RandomForestClassifier
- **Matplotlib** — confusion matrices and visualizations

## How Labels Are Created

Prices are labeled per commodity using percentile thresholds:

```
Low    → Average_Price <= 33rd percentile (for that commodity)
Medium → Average_Price <= 66th percentile (for that commodity)
High   → Average_Price >  66th percentile (for that commodity)
```

This ensures fair comparison across commodities with very different price ranges
(e.g. Garlic at NPR 200 vs Cabbage at NPR 40).

## Label Distribution

| Label | Count | Percentage |
|-------|-------|------------|
| Low | 37,544 | 38.9% |
| Medium | 30,241 | 31.3% |
| High | 28,695 | 29.7% |

## Run Locally

```bash
pip install pandas scikit-learn matplotlib numpy
python price_classification.py
```

Update `DATA_PATH` in the script to point to your Kalimati CSV file.

## Data

Dataset: Kalimati Tarkari Bazar daily price records
Columns: `Commodity, Date, Unit, Min_Price, Max_Price, Average_Price`
Source: Kalimati Fruits and Vegetable Market Development Board

## Sample Prediction

```
Commodity     : Tomato Big(Nepali)
Date          : August 15, 2023
Decision Tree : Medium
Random Forest : Medium
```

## Concepts Applied

- Supervised learning — multi-class classification
- Per-group percentile labeling
- Time-based train/test split (no data leakage)
- Model evaluation: Accuracy, Precision, Recall, F1-score
- Confusion matrix visualization
- 5-fold cross validation
- Feature importance analysis

## Related Project

Price Prediction (Regression): [kalimati-ml-price-prediction](https://github.com/sshrestha000/kalimati-ml-price-prediction)

## Developer

Sushmita Shrestha — [github.com/sshrestha000](https://github.com/sshrestha000)
