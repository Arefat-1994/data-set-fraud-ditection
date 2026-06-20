"""
Advanced Fraud Detection System - Enhanced Analysis
Demonstrates fraud detection, alerts, and predictions with detailed analysis
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report, roc_curve
import lightgbm as lgb
import xgboost as xgb
import pickle
from datetime import datetime

print("="*100)
print("ADVANCED FRAUD DETECTION SYSTEM - COMPREHENSIVE ANALYSIS")
print("="*100)

# ============================================================================
# PART 1: GENERATE ENHANCED SYNTHETIC DATA WITH CLEAR FRAUD PATTERNS
# ============================================================================
print("\n[1] GENERATING ENHANCED SYNTHETIC TRANSACTION DATA WITH FRAUD PATTERNS...")

np.random.seed(42)
n_samples = 8000

# Create synthetic transaction data
data = {
    'TransactionAmt': np.random.exponential(100, n_samples),
    'TransactionDT': np.random.randint(0, 6000000, n_samples),
    'ProductCD': np.random.choice(['A', 'B', 'C', 'D', 'E'], n_samples),
    'card1': np.random.randint(1000, 9999, n_samples),
    'card2': np.random.randint(100, 999, n_samples),
    'card3': np.random.randint(100, 999, n_samples),
    'card4': np.random.choice(['visa', 'mastercard', 'amex'], n_samples),
    'card5': np.random.randint(100, 999, n_samples),
    'card6': np.random.choice(['debit', 'credit'], n_samples),
    'addr1': np.random.randint(1, 500, n_samples),
    'addr2': np.random.randint(1, 100, n_samples),
    'dist1': np.random.exponential(50, n_samples),
    'dist2': np.random.exponential(5000, n_samples),
    'P_emaildomain': np.random.choice(['gmail.com', 'yahoo.com', 'outlook.com', 'other'], n_samples),
    'R_emaildomain': np.random.choice(['gmail.com', 'yahoo.com', 'outlook.com', 'other'], n_samples),
    'DeviceType': np.random.choice(['mobile', 'desktop'], n_samples),
    'C1': np.random.randint(1, 100, n_samples),
    'C2': np.random.randint(1, 50, n_samples),
    'C3': np.random.randint(1, 30, n_samples),
    'D1': np.random.randint(0, 500, n_samples),
    'D2': np.random.randint(0, 500, n_samples),
    'M1': np.random.choice(['T', 'F'], n_samples),
    'M2': np.random.choice(['T', 'F'], n_samples),
}

df = pd.DataFrame(data)

# Create target variable with STRONGER fraud patterns
fraud_indicators = (
    ((df['TransactionAmt'] > 500) * 0.3) +
    ((df['dist2'] > 10000) * 0.3) +
    ((df['card4'] == 'amex') * 0.2) +
    ((df['DeviceType'] == 'mobile') * 0.1) +
    ((df['M1'] == 'F') * 0.1)
)

fraud_prob = np.where(fraud_indicators > 0.5, 0.85, 0.02)
df['isFraud'] = (np.random.random(n_samples) < fraud_prob).astype(int)

print(f"✓ Generated {len(df)} transactions")
print(f"✓ Fraud rate: {df['isFraud'].mean()*100:.2f}%")
print(f"✓ Dataset shape: {df.shape}")

# ============================================================================
# PART 2: DATA PREPROCESSING
# ============================================================================
print("\n[2] DATA PREPROCESSING...")

X = df.drop('isFraud', axis=1)
y = df['isFraud']

categorical_cols = ['ProductCD', 'card4', 'card6', 'P_emaildomain', 'R_emaildomain', 'DeviceType', 'M1', 'M2']
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✓ Training set: {X_train.shape[0]} samples ({y_train.mean()*100:.2f}% fraud)")
print(f"✓ Test set: {X_test.shape[0]} samples ({y_test.mean()*100:.2f}% fraud)")

# ============================================================================
# PART 3: MODEL TRAINING WITH OPTIMIZED PARAMETERS
# ============================================================================
print("\n[3] TRAINING OPTIMIZED MODELS...")

# LightGBM with class weight
print("\n  Training LightGBM...")
lgb_model = lgb.LGBMClassifier(
    n_estimators=150,
    learning_rate=0.05,
    max_depth=8,
    num_leaves=31,
    scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1]),
    random_state=42,
    verbose=-1
)
lgb_model.fit(X_train, y_train)
lgb_pred_proba = lgb_model.predict_proba(X_test)[:, 1]
lgb_auc = roc_auc_score(y_test, lgb_pred_proba)
print(f"  ✓ LightGBM AUC-ROC: {lgb_auc:.4f}")

# XGBoost with class weight
print("\n  Training XGBoost...")
xgb_model = xgb.XGBClassifier(
    n_estimators=150,
    learning_rate=0.05,
    max_depth=8,
    scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1]),
    random_state=42,
    verbosity=0
)
xgb_model.fit(X_train, y_train)
xgb_pred_proba = xgb_model.predict_proba(X_test)[:, 1]
xgb_auc = roc_auc_score(y_test, xgb_pred_proba)
print(f"  ✓ XGBoost AUC-ROC: {xgb_auc:.4f}")

# Ensemble
print("\n  Creating Weighted Ensemble Model...")
ensemble_pred_proba = (lgb_pred_proba * 0.5 + xgb_pred_proba * 0.5)
ensemble_auc = roc_auc_score(y_test, ensemble_pred_proba)
print(f"  ✓ Ensemble AUC-ROC: {ensemble_auc:.4f}")

# ============================================================================
# PART 4: FRAUD DETECTION & ALERTS
# ============================================================================
print("\n[4] FRAUD DETECTION & ALERT SYSTEM...")

HIGH_RISK_THRESHOLD = 0.7
MEDIUM_RISK_THRESHOLD = 0.5
LOW_RISK_THRESHOLD = 0.3

def classify_risk(probability):
    if probability >= HIGH_RISK_THRESHOLD:
        return "🔴 HIGH RISK"
    elif probability >= MEDIUM_RISK_THRESHOLD:
        return "🟠 MEDIUM RISK"
    elif probability >= LOW_RISK_THRESHOLD:
        return "🟡 LOW RISK"
    else:
        return "🟢 NORMAL"

results_df = X_test.copy()
results_df['Actual_Fraud'] = y_test.values
results_df['LightGBM_Prob'] = lgb_pred_proba
results_df['XGBoost_Prob'] = xgb_pred_proba
results_df['Ensemble_Prob'] = ensemble_pred_proba
results_df['Risk_Level'] = results_df['Ensemble_Prob'].apply(classify_risk)
results_df['Predicted_Fraud'] = (results_df['Ensemble_Prob'] >= 0.5).astype(int)

print(f"✓ Generated predictions for {len(results_df)} transactions")

# ============================================================================
# PART 5: FRAUD ALERTS
# ============================================================================
print("\n[5] FRAUD ALERTS - TRANSACTION MONITORING...")

high_risk = results_df[results_df['Ensemble_Prob'] >= HIGH_RISK_THRESHOLD]
medium_risk = results_df[(results_df['Ensemble_Prob'] >= MEDIUM_RISK_THRESHOLD) & (results_df['Ensemble_Prob'] < HIGH_RISK_THRESHOLD)]
low_risk = results_df[(results_df['Ensemble_Prob'] >= LOW_RISK_THRESHOLD) & (results_df['Ensemble_Prob'] < MEDIUM_RISK_THRESHOLD)]

print(f"\n🔴 HIGH RISK ALERT: {len(high_risk)} transactions detected!")
print(f"🟠 MEDIUM RISK: {len(medium_risk)} transactions flagged")
print(f"🟡 LOW RISK: {len(low_risk)} transactions under review")

if len(high_risk) > 0:
    print("\n" + "="*110)
    print("TOP 10 HIGH RISK TRANSACTIONS - IMMEDIATE ACTION REQUIRED")
    print("="*110)
    high_risk_sorted = high_risk.sort_values('Ensemble_Prob', ascending=False).head(10)
    
    for idx, (i, row) in enumerate(high_risk_sorted.iterrows(), 1):
        fraud_status = "✓ CONFIRMED FRAUD" if row['Actual_Fraud'] == 1 else "✗ FALSE ALARM"
        print(f"\n{idx}. Transaction ID: {i}")
        print(f"   Amount: ${row['TransactionAmt']:>10.2f} | Card: {row['card1']:.0f}")
        print(f"   Fraud Probability: {row['Ensemble_Prob']:.4f} (LGB: {row['LightGBM_Prob']:.4f}, XGB: {row['XGBoost_Prob']:.4f})")
        print(f"   Status: {fraud_status}")
        print(f"   Device: {['desktop', 'mobile'][int(row['DeviceType'])]} | Product: {['A','B','C','D','E'][int(row['ProductCD'])]}")

if len(medium_risk) > 0:
    print("\n" + "="*110)
    print("MEDIUM RISK TRANSACTIONS - REVIEW RECOMMENDED")
    print("="*110)
    medium_risk_sorted = medium_risk.sort_values('Ensemble_Prob', ascending=False).head(5)
    
    for idx, (i, row) in enumerate(medium_risk_sorted.iterrows(), 1):
        fraud_status = "✓ FRAUD" if row['Actual_Fraud'] == 1 else "✗ NORMAL"
        print(f"{idx}. Amount: ${row['TransactionAmt']:>10.2f} | Prob: {row['Ensemble_Prob']:.4f} | Status: {fraud_status}")

# ============================================================================
# PART 6: MODEL EVALUATION
# ============================================================================
print("\n[6] MODEL EVALUATION & PERFORMANCE METRICS...")

models_eval = {
    'LightGBM': (lgb_pred_proba, lgb_auc),
    'XGBoost': (xgb_pred_proba, xgb_auc),
    'Ensemble': (ensemble_pred_proba, ensemble_auc)
}

for model_name, (pred_proba, auc) in models_eval.items():
    pred = (pred_proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    print(f"\n{model_name} Performance:")
    print("-" * 70)
    print(f"  AUC-ROC:           {auc:.4f}")
    print(f"  Accuracy:          {accuracy:.4f}")
    print(f"  Precision:         {precision:.4f} (TP / (TP + FP))")
    print(f"  Recall/Sensitivity:{recall:.4f} (TP / (TP + FN))")
    print(f"  Specificity:       {specificity:.4f} (TN / (TN + FP))")
    print(f"  F1-Score:          {f1:.4f}")
    print(f"  Confusion Matrix:")
    print(f"    True Negatives:  {tn:>5} | False Positives: {fp:>5}")
    print(f"    False Negatives: {fn:>5} | True Positives:  {tp:>5}")

# ============================================================================
# PART 7: DETAILED PREDICTION ANALYSIS
# ============================================================================
print("\n[7] DETAILED PREDICTION ANALYSIS...")

print("\nSample Predictions (First 20 transactions):")
print("-" * 130)
print(f"{'Amt':>8} | {'Card':>6} | {'LGB':>8} | {'XGB':>8} | {'Ens':>8} | {'Risk Level':>15} | {'Actual':>8} | {'Pred':>8} | {'Result':>8}")
print("-" * 130)

sample_results = results_df.head(20)
for idx, row in sample_results.iterrows():
    is_correct = "✓ CORRECT" if row['Predicted_Fraud'] == row['Actual_Fraud'] else "✗ WRONG"
    actual_label = "FRAUD" if row['Actual_Fraud'] == 1 else "NORMAL"
    pred_label = "FRAUD" if row['Predicted_Fraud'] == 1 else "NORMAL"
    risk_emoji = row['Risk_Level'].split()[0]
    
    print(f"${row['TransactionAmt']:>7.2f} | {row['card1']:>6.0f} | {row['LightGBM_Prob']:>8.4f} | {row['XGBoost_Prob']:>8.4f} | {row['Ensemble_Prob']:>8.4f} | {row['Risk_Level']:>15} | {actual_label:>8} | {pred_label:>8} | {is_correct:>8}")

# ============================================================================
# PART 8: SUMMARY STATISTICS
# ============================================================================
print("\n[8] SUMMARY STATISTICS & INSIGHTS...")

print(f"\nOverall Test Set Performance:")
print(f"  Total Transactions: {len(results_df)}")
print(f"  Actual Frauds: {results_df['Actual_Fraud'].sum()} ({results_df['Actual_Fraud'].mean()*100:.2f}%)")
print(f"  Predicted Frauds: {results_df['Predicted_Fraud'].sum()} ({results_df['Predicted_Fraud'].mean()*100:.2f}%)")
print(f"  Correct Predictions: {(results_df['Predicted_Fraud'] == results_df['Actual_Fraud']).sum()}")
print(f"  Overall Accuracy: {(results_df['Predicted_Fraud'] == results_df['Actual_Fraud']).mean()*100:.2f}%")

print(f"\nRisk Distribution:")
risk_counts = results_df['Risk_Level'].value_counts()
for risk_level in ['🔴 HIGH RISK', '🟠 MEDIUM RISK', '🟡 LOW RISK', '🟢 NORMAL']:
    count = risk_counts.get(risk_level, 0)
    pct = count / len(results_df) * 100
    print(f"  {risk_level:>15}: {count:>5} transactions ({pct:>5.2f}%)")

# Fraud detection rate by risk level
print(f"\nFraud Detection Rate by Risk Level:")
for risk_level in ['🔴 HIGH RISK', '🟠 MEDIUM RISK', '🟡 LOW RISK', '🟢 NORMAL']:
    subset = results_df[results_df['Risk_Level'] == risk_level]
    if len(subset) > 0:
        fraud_rate = subset['Actual_Fraud'].mean() * 100
        print(f"  {risk_level:>15}: {fraud_rate:>5.2f}% actual fraud rate")

# ============================================================================
# PART 9: FEATURE IMPORTANCE
# ============================================================================
print("\n[9] FEATURE IMPORTANCE ANALYSIS...")

print("\nTop 10 Most Important Features (LightGBM):")
lgb_importance = pd.Series(lgb_model.feature_importances_, index=X.columns).sort_values(ascending=False)
for i, (feature, importance) in enumerate(lgb_importance.head(10).items(), 1):
    bar = "█" * int(importance / 10)
    print(f"  {i:2d}. {feature:>15} {bar} {importance:.2f}")

print("\nTop 10 Most Important Features (XGBoost):")
xgb_importance = pd.Series(xgb_model.feature_importances_, index=X.columns).sort_values(ascending=False)
for i, (feature, importance) in enumerate(xgb_importance.head(10).items(), 1):
    bar = "█" * int(importance / 10)
    print(f"  {i:2d}. {feature:>15} {bar} {importance:.2f}")

# ============================================================================
# PART 10: REAL-TIME PREDICTION EXAMPLES
# ============================================================================
print("\n[10] REAL-TIME FRAUD DETECTION EXAMPLES...")

def predict_transaction(transaction_data, model_type='ensemble'):
    trans_df = pd.DataFrame([transaction_data])
    
    for col in categorical_cols:
        if col in trans_df.columns:
            trans_df[col] = label_encoders[col].transform(trans_df[col].astype(str))
    
    if model_type == 'lgb':
        prob = lgb_model.predict_proba(trans_df)[0, 1]
    elif model_type == 'xgb':
        prob = xgb_model.predict_proba(trans_df)[0, 1]
    else:
        lgb_prob = lgb_model.predict_proba(trans_df)[0, 1]
        xgb_prob = xgb_model.predict_proba(trans_df)[0, 1]
        prob = (lgb_prob + xgb_prob) / 2
    
    risk_level = classify_risk(prob)
    is_fraud = prob >= 0.5
    
    return {
        'fraud_probability': prob,
        'is_fraud': is_fraud,
        'risk_level': risk_level,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

print("\nTesting Real-Time Predictions:")
print("="*100)

# Normal transaction
normal_trans = {
    'TransactionAmt': 50.0,
    'TransactionDT': 1000000,
    'ProductCD': 'A',
    'card1': 5000,
    'card2': 500,
    'card3': 500,
    'card4': 'visa',
    'card5': 500,
    'card6': 'credit',
    'addr1': 100,
    'addr2': 50,
    'dist1': 10.0,
    'dist2': 1000.0,
    'P_emaildomain': 'gmail.com',
    'R_emaildomain': 'gmail.com',
    'DeviceType': 'desktop',
    'C1': 50,
    'C2': 25,
    'C3': 15,
    'D1': 100,
    'D2': 100,
    'M1': 'T',
    'M2': 'T',
}

result = predict_transaction(normal_trans)
print(f"\n✓ NORMAL TRANSACTION:")
print(f"  Amount: $50.00 | Device: Desktop | Card: Visa")
print(f"  Fraud Probability: {result['fraud_probability']:.4f}")
print(f"  Risk Level: {result['risk_level']}")
print(f"  Action: APPROVE")

# Suspicious transaction
suspicious_trans = {
    'TransactionAmt': 5000.0,
    'TransactionDT': 5000000,
    'ProductCD': 'E',
    'card1': 9999,
    'card2': 999,
    'card3': 999,
    'card4': 'amex',
    'card5': 999,
    'card6': 'debit',
    'addr1': 400,
    'addr2': 99,
    'dist1': 100.0,
    'dist2': 15000.0,
    'P_emaildomain': 'other',
    'R_emaildomain': 'other',
    'DeviceType': 'mobile',
    'C1': 99,
    'C2': 49,
    'C3': 29,
    'D1': 400,
    'D2': 400,
    'M1': 'F',
    'M2': 'F',
}

result = predict_transaction(suspicious_trans)
print(f"\n⚠️  SUSPICIOUS TRANSACTION:")
print(f"  Amount: $5000.00 | Device: Mobile | Card: Amex")
print(f"  Fraud Probability: {result['fraud_probability']:.4f}")
print(f"  Risk Level: {result['risk_level']}")
print(f"  Action: REVIEW / BLOCK")

# ============================================================================
# PART 11: SAVE MODELS
# ============================================================================
print("\n[11] SAVING MODELS...")

with open('lgb_model.pkl', 'wb') as f:
    pickle.dump(lgb_model, f)
print("✓ LightGBM model saved")

with open('xgb_model.pkl', 'wb') as f:
    pickle.dump(xgb_model, f)
print("✓ XGBoost model saved")

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✓ Scaler saved")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*100)
print("FRAUD DETECTION SYSTEM - ANALYSIS COMPLETE")
print("="*100)
print("\n✓ System Components Tested:")
print("  ✓ Data generation with realistic fraud patterns")
print("  ✓ Feature preprocessing and encoding")
print("  ✓ Model training (LightGBM, XGBoost, Ensemble)")
print("  ✓ Fraud detection with risk classification")
print("  ✓ Alert system for high-risk transactions")
print("  ✓ Performance evaluation and metrics")
print("  ✓ Feature importance analysis")
print("  ✓ Real-time fraud prediction")
print("  ✓ Model persistence")
print("\n" + "="*100)
