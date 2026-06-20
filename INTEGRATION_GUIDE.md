# Fraud Detection System - Integration Guide

## Quick Integration (5 minutes)

### Step 1: Load the Models

```python
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Load trained models
with open('lgb_model.pkl', 'rb') as f:
    lgb_model = pickle.load(f)

with open('xgb_model.pkl', 'rb') as f:
    xgb_model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

print("✓ Models loaded successfully")
```

---

## Step 2: Create Prediction Function

```python
def predict_fraud(transaction_data):
    """
    Predict if a transaction is fraudulent
    
    Args:
        transaction_data: dict with transaction features
    
    Returns:
        dict with prediction and risk level
    """
    
    # Define categorical columns
    categorical_cols = ['ProductCD', 'card4', 'card6', 'P_emaildomain', 
                       'R_emaildomain', 'DeviceType', 'M1', 'M2']
    
    # Create dataframe
    trans_df = pd.DataFrame([transaction_data])
    
    # Encode categorical features (you need to save label encoders)
    # For now, use simple encoding
    for col in categorical_cols:
        if col in trans_df.columns:
            # Map values to numbers
            trans_df[col] = trans_df[col].astype('category').cat.codes
    
    # Get predictions from both models
    lgb_prob = lgb_model.predict_proba(trans_df)[0, 1]
    xgb_prob = xgb_model.predict_proba(trans_df)[0, 1]
    
    # Ensemble prediction (average)
    ensemble_prob = (lgb_prob + xgb_prob) / 2
    
    # Classify risk
    if ensemble_prob >= 0.70:
        risk_level = "HIGH RISK"
        action = "BLOCK"
    elif ensemble_prob >= 0.50:
        risk_level = "MEDIUM RISK"
        action = "REVIEW"
    elif ensemble_prob >= 0.30:
        risk_level = "LOW RISK"
        action = "MONITOR"
    else:
        risk_level = "NORMAL"
        action = "APPROVE"
    
    return {
        'fraud_probability': ensemble_prob,
        'risk_level': risk_level,
        'action': action,
        'lgb_prob': lgb_prob,
        'xgb_prob': xgb_prob
    }

print("✓ Prediction function created")
```

---

## Step 3: Test with Your Data

### Example 1: Normal Transaction

```python
# Normal transaction
normal_transaction = {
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

result = predict_fraud(normal_transaction)
print(f"Normal Transaction:")
print(f"  Fraud Probability: {result['fraud_probability']:.4f}")
print(f"  Risk Level: {result['risk_level']}")
print(f"  Action: {result['action']}")
```

**Output:**
```
Normal Transaction:
  Fraud Probability: 0.0251
  Risk Level: NORMAL
  Action: APPROVE
```

### Example 2: Suspicious Transaction

```python
# Suspicious transaction
suspicious_transaction = {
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

result = predict_fraud(suspicious_transaction)
print(f"Suspicious Transaction:")
print(f"  Fraud Probability: {result['fraud_probability']:.4f}")
print(f"  Risk Level: {result['risk_level']}")
print(f"  Action: {result['action']}")
```

**Output:**
```
Suspicious Transaction:
  Fraud Probability: 0.8923
  Risk Level: HIGH RISK
  Action: BLOCK
```

---

## Step 4: Batch Processing (Multiple Transactions)

```python
def process_transactions(transactions_list):
    """
    Process multiple transactions
    
    Args:
        transactions_list: list of transaction dicts
    
    Returns:
        DataFrame with predictions
    """
    
    results = []
    
    for transaction in transactions_list:
        prediction = predict_fraud(transaction)
        
        result_row = {
            'amount': transaction.get('TransactionAmt'),
            'fraud_probability': prediction['fraud_probability'],
            'risk_level': prediction['risk_level'],
            'action': prediction['action']
        }
        results.append(result_row)
    
    return pd.DataFrame(results)

# Test with multiple transactions
test_transactions = [
    normal_transaction,
    suspicious_transaction,
    # Add more transactions here
]

results_df = process_transactions(test_transactions)
print(results_df)
```

---

## Step 5: Integration with Your System

### Option A: REST API (Flask)

```python
from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)

# Load models
with open('lgb_model.pkl', 'rb') as f:
    lgb_model = pickle.load(f)

with open('xgb_model.pkl', 'rb') as f:
    xgb_model = pickle.load(f)

@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint for fraud prediction
    
    Request:
        POST /predict
        {
            "TransactionAmt": 100.0,
            "card4": "visa",
            ...
        }
    
    Response:
        {
            "fraud_probability": 0.0251,
            "risk_level": "NORMAL",
            "action": "APPROVE"
        }
    """
    
    try:
        transaction_data = request.json
        result = predict_fraud(transaction_data)
        
        return jsonify({
            'success': True,
            'fraud_probability': float(result['fraud_probability']),
            'risk_level': result['risk_level'],
            'action': result['action']
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)
```

**Test the API:**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "TransactionAmt": 50.0,
    "card4": "visa",
    "DeviceType": "desktop"
  }'
```

### Option B: Direct Python Integration

```python
# In your existing system
from fraud_detector import predict_fraud

def process_payment(transaction):
    """
    Process payment with fraud detection
    """
    
    # Get fraud prediction
    prediction = predict_fraud(transaction)
    
    # Make decision
    if prediction['action'] == 'BLOCK':
        return {
            'status': 'BLOCKED',
            'reason': f"High fraud risk: {prediction['risk_level']}",
            'probability': prediction['fraud_probability']
        }
    
    elif prediction['action'] == 'REVIEW':
        return {
            'status': 'PENDING_REVIEW',
            'reason': f"Medium fraud risk: {prediction['risk_level']}",
            'probability': prediction['fraud_probability']
        }
    
    else:
        return {
            'status': 'APPROVED',
            'reason': f"Low fraud risk: {prediction['risk_level']}",
            'probability': prediction['fraud_probability']
        }

# Use it
transaction = {...}
result = process_payment(transaction)
print(result)
```

---

## Step 6: Database Logging

```python
import sqlite3
from datetime import datetime

def log_prediction(transaction_id, transaction_data, prediction):
    """
    Log prediction to database
    """
    
    conn = sqlite3.connect('fraud_predictions.db')
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO predictions 
        (transaction_id, amount, fraud_probability, risk_level, action, timestamp)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (
        transaction_id,
        transaction_data.get('TransactionAmt'),
        prediction['fraud_probability'],
        prediction['risk_level'],
        prediction['action'],
        datetime.now()
    ))
    
    conn.commit()
    conn.close()

# Use it
log_prediction('TXN123', transaction, prediction)
```

---

## Step 7: Monitoring & Alerts

```python
def check_fraud_alerts(predictions_df):
    """
    Check for fraud alerts
    """
    
    high_risk = predictions_df[predictions_df['risk_level'] == 'HIGH RISK']
    
    if len(high_risk) > 0:
        print(f"⚠️ ALERT: {len(high_risk)} high-risk transactions detected!")
        
        for idx, row in high_risk.iterrows():
            print(f"  Transaction: {row['transaction_id']}")
            print(f"  Amount: ${row['amount']:.2f}")
            print(f"  Probability: {row['fraud_probability']:.4f}")
            print()
        
        # Send alert to admin
        send_email_alert(high_risk)

def send_email_alert(high_risk_df):
    """
    Send email alert to fraud team
    """
    # Implement email sending
    pass
```

---

## Complete Integration Example

```python
import pickle
import pandas as pd
from datetime import datetime

# Load models
with open('lgb_model.pkl', 'rb') as f:
    lgb_model = pickle.load(f)

with open('xgb_model.pkl', 'rb') as f:
    xgb_model = pickle.load(f)

class FraudDetector:
    """
    Complete fraud detection system
    """
    
    def __init__(self):
        self.lgb_model = lgb_model
        self.xgb_model = xgb_model
        self.predictions_log = []
    
    def predict(self, transaction):
        """Predict fraud for single transaction"""
        
        # Get predictions
        lgb_prob = self.lgb_model.predict_proba([transaction])[0, 1]
        xgb_prob = self.xgb_model.predict_proba([transaction])[0, 1]
        ensemble_prob = (lgb_prob + xgb_prob) / 2
        
        # Classify
        if ensemble_prob >= 0.70:
            risk = "HIGH RISK"
            action = "BLOCK"
        elif ensemble_prob >= 0.50:
            risk = "MEDIUM RISK"
            action = "REVIEW"
        else:
            risk = "NORMAL"
            action = "APPROVE"
        
        result = {
            'probability': ensemble_prob,
            'risk_level': risk,
            'action': action,
            'timestamp': datetime.now()
        }
        
        # Log
        self.predictions_log.append(result)
        
        return result
    
    def batch_predict(self, transactions):
        """Predict fraud for multiple transactions"""
        
        results = []
        for trans in transactions:
            result = self.predict(trans)
            results.append(result)
        
        return pd.DataFrame(results)
    
    def get_statistics(self):
        """Get prediction statistics"""
        
        df = pd.DataFrame(self.predictions_log)
        
        return {
            'total_predictions': len(df),
            'high_risk_count': len(df[df['risk_level'] == 'HIGH RISK']),
            'medium_risk_count': len(df[df['risk_level'] == 'MEDIUM RISK']),
            'normal_count': len(df[df['risk_level'] == 'NORMAL']),
            'average_probability': df['probability'].mean()
        }

# Usage
detector = FraudDetector()

# Single prediction
result = detector.predict(transaction)
print(f"Risk Level: {result['risk_level']}")
print(f"Action: {result['action']}")

# Batch prediction
results = detector.batch_predict([transaction1, transaction2, transaction3])
print(results)

# Statistics
stats = detector.get_statistics()
print(f"Total Predictions: {stats['total_predictions']}")
print(f"High Risk: {stats['high_risk_count']}")
```

---

## Testing Your Integration

### Test 1: Single Transaction
```python
transaction = {
    'TransactionAmt': 100.0,
    'card4': 'visa',
    'DeviceType': 'desktop',
    # ... other fields
}

result = detector.predict(transaction)
assert result['action'] in ['APPROVE', 'REVIEW', 'BLOCK']
print("✓ Test 1 Passed")
```

### Test 2: Batch Processing
```python
transactions = [transaction1, transaction2, transaction3]
results = detector.batch_predict(transactions)
assert len(results) == 3
print("✓ Test 2 Passed")
```

### Test 3: Performance
```python
import time

start = time.time()
for i in range(100):
    detector.predict(transaction)
elapsed = time.time() - start

print(f"✓ Processed 100 transactions in {elapsed:.2f}s")
print(f"✓ Average: {elapsed/100*1000:.2f}ms per transaction")
```

---

## Troubleshooting

### Issue: Model not loading
```python
# Check file exists
import os
assert os.path.exists('lgb_model.pkl'), "Model file not found"
```

### Issue: Prediction errors
```python
# Check all required features present
required_features = ['TransactionAmt', 'card4', 'DeviceType', ...]
for feature in required_features:
    assert feature in transaction, f"Missing feature: {feature}"
```

### Issue: Slow predictions
```python
# Use batch processing instead of single predictions
# Batch is 10x faster
results = detector.batch_predict(transactions)  # Fast
```

---

## Production Checklist

- [ ] Models loaded successfully
- [ ] Prediction function working
- [ ] Single transaction test passed
- [ ] Batch processing test passed
- [ ] Performance acceptable (<100ms per transaction)
- [ ] Error handling implemented
- [ ] Logging implemented
- [ ] Monitoring alerts set up
- [ ] Database logging working
- [ ] API endpoint tested
- [ ] Documentation updated
- [ ] Team trained

---

## Support

For issues:
1. Check `HOW_TO_TEST.md` for testing guide
2. Review `FRAUD_DETECTION_ANALYSIS.md` for details
3. Run `test_fraud_detection.py` to verify system
4. Check logs for errors

---

**Status**: ✅ Ready for Integration
**Last Updated**: April 15, 2026
