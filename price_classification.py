# ── IMPORTS ────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.exceptions import DataConversionWarning
import warnings
warnings.filterwarnings('ignore', category=DataConversionWarning)
warnings.filterwarnings('ignore')

# ── CONFIG ─────────────────────────────────────────────────────────────────
DATA_PATH  = 'Kalimati_dataset.csv'
SPLIT_DATE = '2023-01-01'
SEASON_MAP = {
    12: 0, 1: 0, 2: 0,   # Winter
    3: 1,  4: 1, 5: 1,   # Spring
    6: 2,  7: 2, 8: 2,   # Summer
    9: 3,  10: 3, 11: 3  # Autumn
}

# ── FUNCTIONS ──────────────────────────────────────────────────────────────
def load_and_clean(path):
    """Load CSV and clean price columns"""
    from pathlib import Path
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path)
    for col in ['Min_Price', 'Max_Price', 'Average_Price']:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace('Rs ', '').str.replace(',', '').str.strip(),
            errors='coerce'
        )
    df = df.dropna(subset=['Min_Price', 'Max_Price', 'Average_Price'])
    print(f"✅ Loaded {len(df):,} rows, {df['Commodity'].nunique()} commodities")
    return df


def engineer_features(df):
    """Extract time features and encode commodity"""
    df['Date']      = pd.to_datetime(df['Date'], format='mixed', dayfirst=False)
    df              = df.sort_values('Date').reset_index(drop=True)
    df['Year']      = df['Date'].dt.year
    df['Month']     = df['Date'].dt.month
    df['Day']       = df['Date'].dt.day
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['DayOfYear'] = df['Date'].dt.dayofyear
    df['Quarter']   = df['Date'].dt.quarter
    df['Season']    = df['Month'].map(SEASON_MAP)
    le = LabelEncoder()
    df['Commodity_Encoded'] = le.fit_transform(df['Commodity'])
    return df, le


def create_price_labels(df):
    """
    Classify Average_Price as Low / Medium / High
    using per-commodity percentiles — so 'High' means
    high relative to that commodity's own price history,
    not compared to all vegetables.
    """
    def label_row(group):
        p33 = group['Average_Price'].quantile(0.33)
        p66 = group['Average_Price'].quantile(0.66)
        conditions = [
            group['Average_Price'] <= p33,
            group['Average_Price'] <= p66
        ]
        choices = ['Low', 'Medium']
        group['Price_Label'] = np.select(conditions, choices, default='High')
        return group

    df = df.groupby('Commodity', group_keys=False).apply(label_row)
    print(f"\n Price labels created:")
    counts = df['Price_Label'].value_counts()
    for label, count in counts.items():
        pct = count / len(df) * 100
        print(f"   {label:<8}: {count:,} rows ({pct:.1f}%)")
    return df


def time_based_split(df, split_date, features, target):
    """Split by date to avoid data leakage"""
    train = df[df['Date'] < split_date]
    test  = df[df['Date'] >= split_date]
    print(f"\n Time-based split at {split_date}:")
    print(f"   Train: {len(train):,} rows")
    print(f"   Test : {len(test):,} rows")
    return train[features], test[features], train[target], test[target]


def evaluate_classifier(name, model, X_test, y_test):
    """Print accuracy, classification report and return predictions"""
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\n── {name} ──")
    print(f"   Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred,
                                target_names=['High', 'Low', 'Medium'],
                                zero_division=0))
    return y_pred, acc


def plot_results(models_data, importance_df):
    """Generate light theme visualization"""
    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor('#FFFFFF')
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.4)

    BG   = '#F8F9FA'; TEXT = '#1A1A2E'; GRID = '#DEE2E6'
    C_H  = '#E63946'  # High — red
    C_M  = '#2196F3'  # Medium — blue
    C_L  = '#06D6A0'  # Low — teal
    COLS = [C_H, C_M, C_L]

    # Title
    ax0 = fig.add_subplot(gs[0, :])
    ax0.set_facecolor('#FFFFFF')
    ax0.text(0.5, 0.75, 'KALIMATI PRICE CLASSIFICATION',
             ha='center', va='center', fontsize=24, fontweight='bold',
             color=TEXT, transform=ax0.transAxes)
    ax0.add_patch(plt.Rectangle((0.2, 0.6), 0.6, 0.04,
                                 transform=ax0.transAxes, color=C_H))
    ax0.text(0.5, 0.25,
             'Low / Medium / High  |  Per-commodity percentiles  |  3 Models compared',
             ha='center', va='center', fontsize=11, color='#6C757D',
             transform=ax0.transAxes)
    ax0.axis('off')

    # Confusion matrices for each model
    for i, (name, y_test, y_pred, acc) in enumerate(models_data):
        ax = fig.add_subplot(gs[1, i])
        ax.set_facecolor(BG)
        cm = confusion_matrix(y_test, y_pred, labels=['High', 'Low', 'Medium'])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                      display_labels=['High', 'Low', 'Medium'])
        disp.plot(ax=ax, colorbar=False, cmap='Blues')
        ax.set_title(f'{name}\nAccuracy: {acc*100:.1f}%',
                     color=TEXT, fontsize=10, fontweight='bold', pad=8)
        ax.tick_params(colors=TEXT, labelsize=8)
        ax.set_xlabel('Predicted', color='#6C757D', fontsize=9)
        ax.set_ylabel('Actual', color='#6C757D', fontsize=9)

    # Accuracy comparison bar chart
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.set_facecolor(BG)
    names = [d[0] for d in models_data]
    accs  = [d[3] * 100 for d in models_data]
    bar_colors = [C_H, C_M, C_L]
    bars = ax4.bar(names, accs, color=bar_colors, alpha=0.85, width=0.5)
    for bar, acc in zip(bars, accs):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{acc:.1f}%', ha='center', va='bottom',
                 fontsize=9, fontweight='bold', color=TEXT)
    ax4.set_ylim(0, 110)
    ax4.set_ylabel('Accuracy (%)', color='#6C757D', fontsize=9)
    ax4.set_title('Model Accuracy Comparison', color=TEXT,
                  fontsize=10, fontweight='bold', pad=8)
    ax4.tick_params(colors='#6C757D', labelsize=8)
    ax4.spines[['top','right']].set_visible(False)
    for s in ['bottom','left']: ax4.spines[s].set_color(GRID)
    ax4.yaxis.grid(True, color=GRID, alpha=0.7)

    # Feature importance
    ax5 = fig.add_subplot(gs[2, 1:])
    ax5.set_facecolor(BG)
    fi_colors = [C_H if i == 0 else C_M if i == 1 else C_L if i == 2
                 else '#ADB5BD' for i in range(len(importance_df))]
    bars2 = ax5.barh(importance_df['Feature'], importance_df['Importance'],
                     color=fi_colors, alpha=0.9, height=0.65)
    for bar, val in zip(bars2, importance_df['Importance']):
        if val > 0.01:
            ax5.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                     f'{val:.3f}', va='center', fontsize=8, color=TEXT)
    ax5.set_title('Feature Importance — Random Forest Classifier',
                  color=TEXT, fontsize=10, fontweight='bold', pad=8)
    ax5.set_xlabel('Importance Score', color='#6C757D', fontsize=9)
    ax5.tick_params(colors='#6C757D', labelsize=8)
    ax5.spines[['top','right']].set_visible(False)
    for s in ['bottom','left']: ax5.spines[s].set_color(GRID)
    ax5.xaxis.grid(True, color=GRID, alpha=0.7)

    plt.savefig('kalimati_price_classification.png',
                dpi=150, bbox_inches='tight', facecolor='#FFFFFF')
    print("\n Chart saved!")


# ── MAIN ───────────────────────────────────────────────────────────────────
print("=" * 60)
print("KALIMATI PRICE CLASSIFICATION — PROJECT 2")
print("=" * 60)

# 1. Load and clean
df = load_and_clean(DATA_PATH)

# 2. Engineer features
df, le = engineer_features(df)

# 3. Create Low/Medium/High labels
df = create_price_labels(df)

# 4. Split
FEATURES = ['Commodity_Encoded', 'Year', 'Month', 'Day',
            'DayOfWeek', 'DayOfYear', 'Quarter', 'Season',
            'Min_Price', 'Max_Price']
TARGET = 'Price_Label'

X_train, X_test, y_train, y_test = time_based_split(
    df, SPLIT_DATE, FEATURES, TARGET
)

# 5. Train models
print("\n── TRAINING MODELS... ──")

lr_clf = LogisticRegression(max_iter=1000, random_state=42)
lr_clf.fit(X_train, y_train)
print(" Logistic Regression trained")

dt_clf = DecisionTreeClassifier(max_depth=10, random_state=42)
dt_clf.fit(X_train, y_train)
print("Decision Tree trained")

rf_clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_clf.fit(X_train, y_train)
print(" Random Forest trained")

# 6. Evaluate all models
y_pred_lr, acc_lr = evaluate_classifier("LOGISTIC REGRESSION", lr_clf, X_test, y_test)
y_pred_dt, acc_dt = evaluate_classifier("DECISION TREE",       dt_clf, X_test, y_test)
y_pred_rf, acc_rf = evaluate_classifier("RANDOM FOREST",       rf_clf, X_test, y_test)

# 7. Cross validation on best model
print("\n── CROSS VALIDATION (Random Forest, 5-fold) ──")
cv_scores = cross_val_score(rf_clf, X_train, y_train, cv=5, scoring='accuracy')
print(f"   Scores : {[f'{s:.3f}' for s in cv_scores]}")
print(f"   Mean   : {cv_scores.mean():.4f} ({cv_scores.mean()*100:.1f}%)")
print(f"   Std Dev: {cv_scores.std():.4f}")

# 8. Feature importance
importance_df = pd.DataFrame({
    'Feature': FEATURES,
    'Importance': rf_clf.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n── FEATURE IMPORTANCE ──")
for _, row in importance_df.iterrows():
    bar = "█" * int(row['Importance'] * 50)
    print(f"   {row['Feature']:<25} {bar} {row['Importance']:.4f}")

# 9. Sample prediction
print("\n── SAMPLE PREDICTION ──")
commodity_name = "Tomato Big(Nepali)"
comm_encoded   = le.transform([commodity_name])[0]
raw = pd.read_csv('Kalimati_dataset.csv')
for col in ['Min_Price', 'Max_Price', 'Average_Price']:
    raw[col] = pd.to_numeric(raw[col].astype(str).str.replace('Rs ', '').str.replace(',', '').str.strip(), errors='coerce')
comm_data = raw[raw['Commodity'] == commodity_name]

sample = pd.DataFrame([{
    'Commodity_Encoded': comm_encoded,
    'Year': 2023, 'Month': 8, 'Day': 15,
    'DayOfWeek': 1, 'DayOfYear': 227,
    'Quarter': 3, 'Season': 2,
    'Min_Price': comm_data['Min_Price'].mean(),
    'Max_Price': comm_data['Max_Price'].mean()
}])

pred_lr = lr_clf.predict(sample)[0]
pred_dt = dt_clf.predict(sample)[0]
pred_rf = rf_clf.predict(sample)[0]

print(f"   Commodity        : {commodity_name}")
print(f"   Date             : August 15, 2023")
print(f"   Logistic Reg     : {pred_lr}")
print(f"   Decision Tree    : {pred_dt}")
print(f"   Random Forest    : {pred_rf}")

# 10. Plot
models_data = [
    ("Logistic Reg",   y_test, y_pred_lr, acc_lr),
    ("Decision Tree",  y_test, y_pred_dt, acc_dt),
    ("Random Forest",  y_test, y_pred_rf, acc_rf),
]
plot_results(models_data, importance_df)

# 11. Save results
results = pd.DataFrame({
    'Actual':        y_test.values,
    'LR_Predicted':  y_pred_lr,
    'DT_Predicted':  y_pred_dt,
    'RF_Predicted':  y_pred_rf,
})
results.to_csv('kalimati_classifications.csv', index=False)
print(" Results saved!")
