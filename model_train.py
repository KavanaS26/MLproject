import pandas as pd
import numpy as np
import joblib
import json
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE

# ── 1. Load ──────────────────────────────────────────────────────────────────
df = pd.read_csv('train.csv')
print(f"Shape: {df.shape}")
print(df['Class/ASD'].value_counts())

# ── 2. Preprocess ─────────────────────────────────────────────────────────────
df = df.drop(columns=['ID', 'age_desc'])

cat_cols = ['gender', 'ethnicity', 'jaundice', 'austim',
            'contry_of_res', 'used_app_before', 'relation']

encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le          # save each encoder

X = df.drop(columns=['Class/ASD'])
y = df['Class/ASD']

# ── 3. Split ──────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 4. SMOTE on training set only ─────────────────────────────────────────────
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
print(f"After SMOTE — train size: {X_train_res.shape[0]}")

# ── 5. Train models ───────────────────────────────────────────────────────────
rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
rf.fit(X_train_res, y_train_res)    # ← use SMOTE data

xgb = XGBClassifier(scale_pos_weight=4, n_estimators=100,
                    random_state=42, eval_metric='logloss')
xgb.fit(X_train_res, y_train_res)   # ← use SMOTE data

# ── 6. Evaluate ───────────────────────────────────────────────────────────────
for name, model in [('Random Forest', rf), ('XGBoost', xgb)]:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    print(f'\n=== {name} ===')
    print(classification_report(y_test, y_pred))
    print(f'ROC-AUC: {roc_auc_score(y_test, y_prob):.3f}')

# ── 7. Save model + metadata ──────────────────────────────────────────────────
joblib.dump(rf, 'autism_model.pkl')
print("\n✅ Model saved → autism_model.pkl")

json.dump(list(X.columns), open('feature_columns.json', 'w'))
print("✅ Features saved → feature_columns.json")

joblib.dump(encoders, 'encoders.pkl')
print("✅ Encoders saved → encoders.pkl")