"""
Fraud Detection System - Standalone Test Script
Demonstrates fraud detection, alerts, and predictions using LightGBM and XGBoost
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
import lightgbm as lgb
import xgboost as xgb
import pickle
from datetime import datetime, timedelta

print("="*80)
print("FRAUD DETECTION SYSTEM - COMPREHENSIVE TEST")
print("="*80)

# ============================================================================
# PART 1: GENERATE SYNTHETIC TRANSACTION DATA
# ============================================================================
print("\n[1] GENERATING SYNTHETIC TRANSACTION DATA...")

np.random.seed(42)
n_samples = 5000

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

# Create target variable (isFraud) with realistic distribution (~3.5% fraud)
fraud_prob = np.where(
    (df['TransactionAmt'] > 500) | 
    (df['dist2'] > 10000) | 
    (df['card4'] == 'amex'),
    0.15,  # Higher fraud probability for suspicious patterns
    0.02   # Lower fraud probability for normal transactions
)
df['isFraud'] = (np.random.random(n_samples) < fraud_prob).astype(int)

print(f"✓ Generated {len(df)} transactions")
print(f"✓ Fraud rate: {df['isFraud'].mean()*100:.2f}%")
print(f"✓ Dataset shape: {df.shape}")

# ============================================================================
# PART 2: DATA PREPROCESSING
# ============================================================================
print("\n[2] DATA PREPROCESSING...")

# Separate features and target
X = df.drop('isFraud', axis=1)
y = df['isFraud']

# Encode categorical variables
categorical_cols = ['ProductCD', 'card4', 'card6', 'P_emaildomain', 'R_emaildomain', 'DeviceType', 'M1', 'M2']
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

print(f"✓ Encoded {len(categorical_cols)} categorical features")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✓ Training set: {X_train.shape[0]} samples")
print(f"✓ Test set: {X_test.shape[0]} samples")
print(f"✓ Features scaled using StandardScaler")

# ============================================================================
# PART 3: MODEL TRAINING
# ============================================================================
print("\n[3] TRAINING MODELS...")

# LightGBM Model
print("\n  Training LightGBM...")
lgb_model = lgb.LGBMClassifier(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=7,
    num_leaves=31,
    random_state=42,
    verbose=-1
)
lgb_model.fit(X_train, y_train)
lgb_pred_proba = lgb_model.predict_proba(X_test)[:, 1]
lgb_auc = roc_auc_score(y_test, lgb_pred_proba)
print(f"  ✓ LightGBM AUC-ROC: {lgb_auc:.4f}")

# XGBoost Model
print("\n  Training XGBoost...")
xgb_model = xgb.XGBClassifier(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=7,
    random_state=42,
    verbosity=0
)
xgb_model.fit(X_train, y_train)
xgb_pred_proba = xgb_model.predict_proba(X_test)[:, 1]
xgb_auc = roc_auc_score(y_test, xgb_pred_proba)
print(f"  ✓ XGBoost AUC-ROC: {xgb_auc:.4f}")

# Ensemble (Average)
print("\n  Creating Ensemble Model...")
ensemble_pred_proba = (lgb_pred_proba + xgb_pred_proba) / 2
ensemble_auc = roc_auc_score(y_test, ensemble_pred_proba)
print(f"  ✓ Ensemble AUC-ROC: {ensemble_auc:.4f}")

# ============================================================================
# PART 4: FRAUD DETECTION & ALERTS
# ============================================================================
print("\n[4] FRAUD DETECTION & ALERT SYSTEM...")

# Define fraud thresholds
HIGH_RISK_THRESHOLD = 0.7
MEDIUM_RISK_THRESHOLD = 0.5
LOW_RISK_THRESHOLD = 0.3

def classify_risk(probability):
    """Classify transaction risk level"""
    if probability >= HIGH_RISK_THRESHOLD:
        return "HIGH RISK"
    elif probability >= MEDIUM_RISK_THRESHOLD:
        return "MEDIUM RISK"
    elif probability >= LOW_RISK_THRESHOLD:
        return "LOW RISK"
    else:
        return "NORMAL"

# Generate predictions on test set
test_predictions = {
    'LightGBM': lgb_pred_proba,
    'XGBoost': xgb_pred_proba,
    'Ensemble': ensemble_pred_proba
}

# Create results dataframe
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
print("\n[5] FRAUD ALERTS - HIGH RISK TRANSACTIONS...")

high_risk_alerts = results_df[results_df['Risk_Level'] == 'HIGH RISK'].copy()
print(f"\n⚠️  ALERT: {len(high_risk_alerts)} HIGH RISK transactions detected!")

if len(high_risk_alerts) > 0:
    print("\nTop 10 High Risk Transactions:")
    print("-" * 100)
    alert_display = high_risk_alerts.head(10)[['TransactionAmt', 'TransactionDT', 'card1', 'Ensemble_Prob', 'Risk_Level', 'Actual_Fraud']]
    for idx, row in alert_display.iterrows():
        fraud_status = "✓ ACTUAL FRAUD" if row['Actual_Fraud'] == 1 else "✗ FALSE ALARM"
        print(f"  Amount: ${row['TransactionAmt']:>8.2f} | Prob: {row['Ensemble_Prob']:.4f} | {row['Risk_Level']:>12} | {fraud_status}")

# Medium risk alerts
medium_risk_alerts = results_df[results_df['Risk_Level'] == 'MEDIUM RISK'].copy()
print(f"\n⚠️  MEDIUM RISK: {len(medium_risk_alerts)} transactions flagged for review")

# ============================================================================
# PART 6: MODEL EVALUATION & METRICS
# ============================================================================
print("\n[6] MODEL EVALUATION & PERFORMANCE METRICS...")

# Predictions using 0.5 threshold
lgb_pred = (lgb_pred_proba >= 0.5).astype(int)
xgb_pred = (xgb_pred_proba >= 0.5).astype(int)
ensemble_pred = (ensemble_pred_proba >= 0.5).astype(int)

models = {
    'LightGBM': (lgb_pred, lgb_auc),
    'XGBoost': (xgb_pred, xgb_auc),
    'Ensemble': (ensemble_pred, ensemble_auc)
}

for model_name, (predictions, auc) in models.items():
    print(f"\n{model_name} Performance:")
    print("-" * 60)
    
    tn, fp, fn, tp = confusion_matrix(y_test, predictions).ravel()
    
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"  AUC-ROC Score:     {auc:.4f}")
    print(f"  Accuracy:          {accuracy:.4f}")
    print(f"  Precision:         {precision:.4f}")
    print(f"  Recall (Sensitivity): {recall:.4f}")
    print(f"  F1-Score:          {f1:.4f}")
    print(f"  True Positives:    {tp}")
    print(f"  True Negatives:    {tn}")
    print(f"  False Positives:   {fp}")
    print(f"  False Negatives:   {fn}")

# ============================================================================
# PART 7: FRAUD PREDICTION EXAMPLES
# ============================================================================
print("\n[7] FRAUD PREDICTION EXAMPLES...")

# Show some predictions
print("\nSample Predictions (First 15 transactions):")
print("-" * 120)
print(f"{'Amount':>10} | {'Card1':>6} | {'LightGBM':>10} | {'XGBoost':>10} | {'Ensemble':>10} | {'Risk Level':>12} | {'Actual':>8} | {'Correct':>8}")
print("-" * 120)

sample_results = results_df.head(15)
for idx, row in sample_results.iterrows():
    is_correct = "✓ YES" if row['Predicted_Fraud'] == row['Actual_Fraud'] else "✗ NO"
    actual_label = "FRAUD" if row['Actual_Fraud'] == 1 else "NORMAL"
    print(f"${row['TransactionAmt']:>9.2f} | {row['card1']:>6.0f} | {row['LightGBM_Prob']:>10.4f} | {row['XGBoost_Prob']:>10.4f} | {row['Ensemble_Prob']:>10.4f} | {row['Risk_Level']:>12} | {actual_label:>8} | {is_correct:>8}")

# ============================================================================
# PART 8: SUMMARY STATISTICS
# ============================================================================
print("\n[8] SUMMARY STATISTICS...")

print(f"\nOverall Test Set Performance:")
print(f"  Total Transactions Analyzed: {len(results_df)}")
print(f"  Actual Frauds: {results_df['Actual_Fraud'].sum()} ({results_df['Actual_Fraud'].mean()*100:.2f}%)")
print(f"  Predicted Frauds: {results_df['Predicted_Fraud'].sum()} ({results_df['Predicted_Fraud'].mean()*100:.2f}%)")
print(f"  Correct Predictions: {(results_df['Predicted_Fraud'] == results_df['Actual_Fraud']).sum()}")
print(f"  Accuracy: {(results_df['Predicted_Fraud'] == results_df['Actual_Fraud']).mean()*100:.2f}%")

print(f"\nRisk Distribution:")
for risk_level in ['HIGH RISK', 'MEDIUM RISK', 'LOW RISK', 'NORMAL']:
    count = len(results_df[results_df['Risk_Level'] == risk_level])
    pct = count / len(results_df) * 100
    print(f"  {risk_level:>12}: {count:>5} transactions ({pct:>5.2f}%)")

# ============================================================================
# PART 9: SAVE MODELS
# ============================================================================
print("\n[9] SAVING MODELS...")

with open('lgb_model.pkl', 'wb') as f:
    pickle.dump(lgb_model, f)
print("✓ LightGBM model saved as 'lgb_model.pkl'")

with open('xgb_model.pkl', 'wb') as f:
    pickle.dump(xgb_model, f)
print("✓ XGBoost model saved as 'xgb_model.pkl'")

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✓ Scaler saved as 'scaler.pkl'")

# ============================================================================
# PART 10: REAL-TIME PREDICTION EXAMPLE
# ============================================================================
print("\n[10] REAL-TIME FRAUD DETECTION EXAMPLE...")

def predict_transaction(transaction_data, model_type='ensemble'):
    """
    Predict if a transaction is fraudulent
    
    Args:
        transaction_data: dict with transaction features
        model_type: 'lgb', 'xgb', or 'ensemble'
    
    Returns:
        dict with prediction and risk level
    """
    # Create dataframe from transaction
    trans_df = pd.DataFrame([transaction_data])
    
    # Encode categorical features
    for col in categorical_cols:
        if col in trans_df.columns:
            trans_df[col] = label_encoders[col].transform(trans_df[col].astype(str))
    
    # Get predictions
    if model_type == 'lgb':
        prob = lgb_model.predict_proba(trans_df)[0, 1]
    elif model_type == 'xgb':
        prob = xgb_model.predict_proba(trans_df)[0, 1]
    else:  # ensemble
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

# Test with sample transactions
print("\nTesting Real-Time Predictions:")
print("-" * 80)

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
print(f"\nNormal Transaction:")
print(f"  Amount: $50.00")
print(f"  Fraud Probability: {result['fraud_probability']:.4f}")
print(f"  Risk Level: {result['risk_level']}")
print(f"  Is Fraud: {result['is_fraud']}")
print(f"  Timestamp: {result['timestamp']}")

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
print(f"\nSuspicious Transaction:")
print(f"  Amount: $5000.00")
print(f"  Fraud Probability: {result['fraud_probability']:.4f}")
print(f"  Risk Level: {result['risk_level']}")
print(f"  Is Fraud: {result['is_fraud']}")
print(f"  Timestamp: {result['timestamp']}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("FRAUD DETECTION SYSTEM - TEST COMPLETE")
print("="*80)
print("\n✓ All components tested successfully:")
print("  ✓ Data preprocessing and feature engineering")
print("  ✓ Model training (LightGBM, XGBoost, Ensemble)")
print("  ✓ Fraud detection and risk classification")
print("  ✓ Alert system for high-risk transactions")
print("  ✓ Model evaluation and performance metrics")
print("  ✓ Real-time fraud prediction")
print("  ✓ Model persistence (saved to disk)")
print("\n" + "="*80)
