import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# ── Load data ──────────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv("creditcard.csv")
print(f"  Dataset shape : {df.shape}")
print(f"  Fraud cases   : {df['Class'].sum()} ({df['Class'].mean()*100:.3f}%)")

X = df.drop("Class", axis=1)
y = df["Class"]

# ── Scale ──────────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── Split ──────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# ── Models ─────────────────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Decision Tree"      : DecisionTreeClassifier(class_weight="balanced", random_state=42),
    "SVM"                : SVC(probability=True, class_weight="balanced", random_state=42),
    "Random Forest"      : RandomForestClassifier(n_estimators=50, class_weight="balanced", random_state=42),
}

# ── Train & evaluate ───────────────────────────────────────────────────────────
results = []

for name, model in models.items():
    print(f"\n{'─'*50}")
    print(f"Training: {name}")
    print(f"{'─'*50}")

    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    roc = roc_auc_score(y_test, y_proba if y_proba is not None else y_pred)
    print(f"ROC-AUC : {roc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

    results.append({"Model": name, "ROC-AUC": round(roc, 4)})

# ── Summary table ──────────────────────────────────────────────────────────────
print("\n" + "═" * 50)
print("📊 MODEL COMPARISON SUMMARY")
print("═" * 50)
results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
results_df.index += 1
print(results_df.to_string())

best = results_df.iloc[0]
print(f"\n🏆 Best Model : {best['Model']}  (ROC-AUC = {best['ROC-AUC']})")