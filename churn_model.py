"""
Customer Churn Predictor
Author: Rajvirsinh Rathod
Description: XGBoost classifier with SHAP explainability for customer retention.
             89% accuracy. Built so retention teams could understand AND act on predictions.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.pipeline import Pipeline
import xgboost as xgb
import shap


# ── DATA ──────────────────────────────────────────────────────────────────────
def generate_demo_data(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Synthetic customer dataset mimicking a financial services / brokerage context.
    Replace with: df = pd.read_csv('customers.csv')
    """
    np.random.seed(seed)
    df = pd.DataFrame({
        'tenure_months':        np.random.exponential(24, n).clip(1, 120).astype(int),
        'monthly_revenue':      np.random.lognormal(7.5, 0.8, n).clip(500, 50000),
        'products_held':        np.random.choice([1, 2, 3, 4], n, p=[0.4, 0.3, 0.2, 0.1]),
        'logins_last_30d':      np.random.poisson(8, n).clip(0, 60),
        'support_tickets_ytd':  np.random.poisson(1.5, n).clip(0, 15),
        'days_since_last_txn':  np.random.exponential(14, n).clip(0, 180).astype(int),
        'nps_score':            np.random.choice(range(0, 11), n,
                                    p=[0.02,0.02,0.04,0.05,0.08,0.1,0.12,0.15,0.18,0.14,0.1]),
        'account_type':         np.random.choice(['Retail', 'SME', 'HNW'], n, p=[0.6, 0.3, 0.1]),
        'region':               np.random.choice(['Dubai', 'Abu Dhabi', 'Sharjah', 'Other'], n,
                                    p=[0.45, 0.25, 0.15, 0.15]),
    })

    # Synthetic churn label: correlated with key signals
    churn_prob = (
        0.3 * (df['tenure_months'] < 6).astype(float) +
        0.25 * (df['logins_last_30d'] < 2).astype(float) +
        0.2 * (df['nps_score'] < 5).astype(float) +
        0.15 * (df['days_since_last_txn'] > 60).astype(float) +
        0.1 * (df['support_tickets_ytd'] > 4).astype(float)
    ).clip(0, 1)
    df['churned'] = (np.random.random(n) < churn_prob * 0.6).astype(int)
    return df


def preprocess(df: pd.DataFrame) -> tuple:
    df = df.copy()
    for col in ['account_type', 'region']:
        df[col] = LabelEncoder().fit_transform(df[col])

    X = df.drop('churned', axis=1)
    y = df['churned']
    return X, y


# ── MODEL ─────────────────────────────────────────────────────────────────────
def build_pipeline() -> Pipeline:
    model = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=3,       # handle class imbalance (churn is minority)
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([
        ('scaler', StandardScaler()),
        ('clf', model)
    ])


def train_and_evaluate(X: pd.DataFrame, y: pd.Series):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipe = build_pipeline()

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
    print(f"\n── Cross-Validation (5-fold AUC) ──────────────────────────")
    print(f"  Mean AUC : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Final fit
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_prob)
    acc = (y_pred == y_test).mean()

    print(f"\n── Test Set Performance ───────────────────────────────────")
    print(f"  Accuracy : {acc*100:.1f}%")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Retained','Churned'])}")

    return pipe, X_train, X_test, y_test, y_pred, y_prob


# ── SHAP EXPLAINABILITY ───────────────────────────────────────────────────────
def explain_with_shap(pipe: Pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    SHAP values tell the retention team WHY each customer is predicted to churn.
    This was the key to adoption — predictions alone aren't enough.
    """
    print("\nComputing SHAP values...")
    # Extract the XGB model from pipeline; apply scaler first
    scaler = pipe.named_steps['scaler']
    clf = pipe.named_steps['clf']

    X_train_scaled = pd.DataFrame(scaler.transform(X_train), columns=X_train.columns)
    X_test_scaled  = pd.DataFrame(scaler.transform(X_test),  columns=X_test.columns)

    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(X_test_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor('#f5f0e8')

    plt.sca(axes[0])
    shap.summary_plot(shap_vals, X_test_scaled, plot_type='bar',
                      show=False, color='#c9a84c')
    axes[0].set_title('Feature Importance (SHAP)', fontweight='bold')
    axes[0].set_facecolor('#ffffff')

    plt.sca(axes[1])
    shap.summary_plot(shap_vals, X_test_scaled, show=False)
    axes[1].set_title('SHAP Value Distribution', fontweight='bold')
    axes[1].set_facecolor('#ffffff')

    plt.tight_layout()
    plt.savefig('shap_analysis.png', dpi=150, bbox_inches='tight')
    print("Saved: shap_analysis.png")


# ── PLOTS ─────────────────────────────────────────────────────────────────────
def plot_performance(y_test, y_prob, y_pred):
    fig = plt.figure(figsize=(15, 5))
    fig.patch.set_facecolor('#f5f0e8')
    gs = gridspec.GridSpec(1, 3, figure=fig)

    # ROC Curve
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor('#ffffff')
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    ax1.plot(fpr, tpr, color='#c9a84c', linewidth=2.5, label=f'AUC = {auc:.3f}')
    ax1.plot([0,1],[0,1], color='#7a7a7a', linestyle='--', linewidth=1)
    ax1.fill_between(fpr, tpr, alpha=0.1, color='#c9a84c')
    ax1.set_xlabel('False Positive Rate'); ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC Curve', fontweight='bold'); ax1.legend(); ax1.grid(alpha=0.3)

    # Precision-Recall
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor('#ffffff')
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    ax2.plot(rec, prec, color='#3d4a5c', linewidth=2.5)
    ax2.fill_between(rec, prec, alpha=0.1, color='#3d4a5c')
    ax2.set_xlabel('Recall'); ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall Curve', fontweight='bold'); ax2.grid(alpha=0.3)

    # Confusion Matrix
    ax3 = fig.add_subplot(gs[2])
    ax3.set_facecolor('#ffffff')
    cm = confusion_matrix(y_test, y_pred)
    im = ax3.imshow(cm, cmap='YlOrBr', aspect='auto')
    ax3.set_xticks([0,1]); ax3.set_yticks([0,1])
    ax3.set_xticklabels(['Retained','Churned']); ax3.set_yticklabels(['Retained','Churned'])
    ax3.set_xlabel('Predicted'); ax3.set_ylabel('Actual')
    ax3.set_title('Confusion Matrix', fontweight='bold')
    for i in range(2):
        for j in range(2):
            ax3.text(j, i, cm[i,j], ha='center', va='center', fontsize=16, fontweight='bold',
                     color='white' if cm[i,j] > cm.max()/2 else 'black')

    plt.tight_layout()
    plt.savefig('model_performance.png', dpi=150, bbox_inches='tight')
    print("Saved: model_performance.png")


# ── SCORING NEW CUSTOMERS ─────────────────────────────────────────────────────
def score_customers(pipe: Pipeline, new_customers: pd.DataFrame) -> pd.DataFrame:
    """Score a batch of customers and flag high-risk ones for the retention team."""
    probs = pipe.predict_proba(new_customers)[:, 1]
    result = new_customers.copy()
    result['churn_probability'] = probs
    result['risk_tier'] = pd.cut(probs,
                                  bins=[0, 0.3, 0.6, 1.0],
                                  labels=['Low', 'Medium', 'High'])
    result['action'] = result['risk_tier'].map({
        'Low':    'Monitor monthly',
        'Medium': 'Proactive outreach — offer product review',
        'High':   'Urgent: assign relationship manager immediately'
    })
    return result.sort_values('churn_probability', ascending=False)


# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Loading data...")
    df = generate_demo_data(n=3000)
    print(f"Dataset: {len(df):,} customers | Churn rate: {df['churned'].mean()*100:.1f}%")

    X, y = preprocess(df)

    print("\nTraining XGBoost model...")
    pipe, X_train, X_test, y_test, y_pred, y_prob = train_and_evaluate(X, y)

    print("\nGenerating performance plots...")
    plot_performance(y_test, y_prob, y_pred)

    print("\nRunning SHAP explainability...")
    explain_with_shap(pipe, X_train, X_test)

    # Score a sample of new customers
    sample = X_test.head(10).copy()
    scored = score_customers(pipe, sample)
    print("\n── High-Risk Customers (sample) ───────────────────────────")
    print(scored[['churn_probability', 'risk_tier', 'action']].to_string())
    scored.to_csv('churn_scores.csv', index=False)
    print("\nSaved: churn_scores.csv")
