import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
import pickle

print("Loading data...")
df = pd.read_csv("creditcard.csv")
print(f"  Dataset shape: {df.shape}")
print(f"  Fraud cases : {df['Class'].sum()} ({df['Class'].mean()*100:.3f}%)")

# ── Features & target ──────────────────────────────────────────────────────────
X = df.drop("Class", axis=1)
y = df["Class"]

# ── Scale ──────────────────────────────────────────────────────────────────────
print("\nScaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── Split ──────────────────────────────────────────────────────────────────────
print("Splitting into train / test sets (80 / 20, stratified)...")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# ── Train ──────────────────────────────────────────────────────────────────────
print("\nTraining Logistic Regression...")
model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

# ── Evaluate ───────────────────────────────────────────────────────────────────
y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]
roc     = roc_auc_score(y_test, y_proba)

print(f"\nROC-AUC Score : {roc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

# ── Save ───────────────────────────────────────────────────────────────────────
print("Saving model and scaler...")
pickle.dump(model,  open("model.pkl",  "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
print("✅ model.pkl and scaler.pkl saved successfully!")