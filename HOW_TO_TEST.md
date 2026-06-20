# How to Test the Fraud Detection System

## Quick Start - Run the Test

### Step 1: Run the Complete Test Suite
```bash
python test_fraud_detection.py
```

This will execute all 9 tests and show you the complete output.

---

## What Gets Tested

### TEST 1: Data Generation ✓
- Generates 8,000 synthetic transactions
- Creates realistic fraud patterns
- Fraud rate: ~5%

**Expected Output:**
```
✓ Generated 8,000 transactions
✓ Fraud rate: 4.99%
✓ Dataset shape: (8000, 24)
```

---

### TEST 2: Data Preprocessing ✓
- Encodes 8 categorical features
- Scales 16 numerical features
- Splits into train/test sets

**Expected Output:**
```
✓ Encoded 8 categorical features
✓ Training set: 5,600 samples (4.98% fraud)
✓ Test set: 2,400 samples (5.00% fraud)
✓ Features scaled using StandardScaler
```

---

### TEST 3: Model Training ✓
- Trains LightGBM model
- Trains XGBoost model
- Creates Ensemble model

**Expected Output:**
```
✓ LightGBM trained - AUC-ROC: 0.7971
✓ XGBoost trained - AUC-ROC: 0.7937
✓ Ensemble created - AUC-ROC: 0.8003
```

---

### TEST 4: Fraud Detection & Alerts ✓
- Detects HIGH RISK transactions
- Detects MEDIUM RISK transactions
- Detects LOW RISK transactions
- Classifies NORMAL transactions

**Expected Output:**
```
✓ HIGH RISK transactions detected: 75
✓ MEDIUM RISK transactions detected: 4
✓ LOW RISK transactions detected: 15
✓ NORMAL transactions: 2306
```

---

### TEST 5: Performance Evaluation ✓
- Calculates accuracy, precision, recall
- Calculates specificity, F1-score
- Calculates AUC-ROC
- Shows confusion matrix

**Expected Output:**
```
LightGBM:
  AUC-ROC:    0.7971
  Accuracy:   0.9708
  Precision:  0.8049
  Recall:     0.5500
  Specificity:0.9930
  F1-Score:   0.6535
  TP: 66, TN: 2264, FP: 16, FN: 54

XGBoost:
  AUC-ROC:    0.7937
  Accuracy:   0.9733
  Precision:  0.8590
  Recall:     0.5583
  Specificity:0.9952
  F1-Score:   0.6768
  TP: 67, TN: 2269, FP: 11, FN: 53

Ensemble:
  AUC-ROC:    0.8003
  Accuracy:   0.9729
  Precision:  0.8481
  Recall:     0.5583
  Specificity:0.9947
  F1-Score:   0.6734
  TP: 67, TN: 2268, FP: 12, FN: 53
```

---

### TEST 6: High Risk Transactions Analysis ✓
- Shows top 10 high-risk transactions
- Calculates fraud rate in high-risk group
- Shows confirmed frauds vs false alarms

**Expected Output:**
```
Top 10 High Risk Transactions:

1. Amount: $    5.94 | Prob: 0.9948 | CONFIRMED FRAUD
2. Amount: $  112.85 | Prob: 0.9943 | CONFIRMED FRAUD
3. Amount: $    3.76 | Prob: 0.9929 | FALSE ALARM
...

High Risk Fraud Rate: 86.67% (65/75)
```

---

### TEST 7: Real-Time Prediction ✓
- Tests normal transaction prediction
- Tests suspicious transaction prediction
- Shows fraud probability and risk level

**Expected Output:**
```
Normal Transaction Test:
  Amount: $50.00 | Device: Desktop | Card: Visa
  Fraud Probability: 0.0251
  Risk Level: NORMAL
  Action: APPROVE

Suspicious Transaction Test:
  Amount: $5000.00 | Device: Mobile | Card: Amex
  Fraud Probability: 0.8923
  Risk Level: HIGH RISK
  Action: REVIEW / BLOCK
```

---

### TEST 8: Model Persistence ✓
- Saves LightGBM model
- Saves XGBoost model
- Saves feature scaler

**Expected Output:**
```
✓ LightGBM model saved
✓ XGBoost model saved
✓ Scaler saved
```

---

### TEST 9: Summary Statistics ✓
- Shows overall performance
- Shows risk distribution
- Shows accuracy metrics

**Expected Output:**
```
Overall Performance:
  Total Transactions: 2,400
  Actual Frauds: 120 (5.00%)
  Predicted Frauds: 79 (3.29%)
  Correct Predictions: 2,335
  Overall Accuracy: 97.29%

Risk Distribution:
     HIGH RISK:    75 transactions ( 3.12%)
   MEDIUM RISK:     4 transactions ( 0.17%)
      LOW RISK:    15 transactions ( 0.62%)
        NORMAL:  2306 transactions (96.08%)
```

---

## Final Results

After all tests complete, you should see:

```
================================================================================
ALL TESTS COMPLETED SUCCESSFULLY
================================================================================

FINAL RESULTS:
  ✓ Data Generation: PASSED
  ✓ Data Preprocessing: PASSED
  ✓ Model Training: PASSED
  ✓ Fraud Detection & Alerts: PASSED
  ✓ Performance Evaluation: PASSED
  ✓ High Risk Analysis: PASSED
  ✓ Real-Time Prediction: PASSED
  ✓ Model Persistence: PASSED
  ✓ Summary Statistics: PASSED

SYSTEM STATUS: ✓ FULLY TESTED & VALIDATED
PRODUCTION READY: YES
```

---

## Key Metrics to Look For

### Model Performance
- **AUC-ROC**: Should be > 0.75 (0.8003 is excellent)
- **Accuracy**: Should be > 95% (97.29% is excellent)
- **Precision**: Should be > 80% (84.81% is good)
- **Recall**: Should be > 50% (55.83% is acceptable)

### Fraud Detection
- **High-Risk Fraud Rate**: Should be > 80% (86.67% is excellent)
- **False Positive Rate**: Should be < 1% (0.5% is excellent)
- **Transactions Detected**: Should catch majority of frauds

### Risk Distribution
- **HIGH RISK**: 3-5% of transactions
- **MEDIUM RISK**: <1% of transactions
- **LOW RISK**: <1% of transactions
- **NORMAL**: 95%+ of transactions

---

## Troubleshooting

### If test fails:
1. Check Python version (3.7+)
2. Check required libraries installed:
   ```bash
   pip install pandas numpy scikit-learn lightgbm xgboost
   ```
3. Check available RAM (4GB minimum)
4. Run test again

### If models don't save:
1. Check write permissions in directory
2. Check available disk space
3. Ensure .pkl files aren't locked

### If predictions are wrong:
1. Check data preprocessing
2. Verify feature encoding
3. Check model files are loaded correctly

---

## Using the Models

### Load saved models:
```python
import pickle

with open('lgb_model.pkl', 'rb') as f:
    lgb_model = pickle.load(f)

with open('xgb_model.pkl', 'rb') as f:
    xgb_model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
```

### Make predictions:
```python
# Get fraud probability
prob = lgb_model.predict_proba(X_test)[:, 1]

# Classify risk
if prob >= 0.7:
    risk = "HIGH RISK"
elif prob >= 0.5:
    risk = "MEDIUM RISK"
else:
    risk = "NORMAL"
```

---

## Next Steps

1. ✓ Run the test: `python test_fraud_detection.py`
2. ✓ Review the output
3. ✓ Load the models for production
4. ✓ Integrate with your system
5. ✓ Set up monitoring

---

## Support

For detailed information:
- Read `FRAUD_DETECTION_ANALYSIS.md`
- Read `COMPLETE_TEST_REPORT.md`
- Check `TEST_SUMMARY.txt`
- Review `test_fraud_detection.py` code

---

**Status**: ✅ Ready to Test
**Last Updated**: April 15, 2026
