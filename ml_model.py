import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# --- 1. Load Extracted Features ---
csv_path = "all_sessions_stress_features.csv"

if not os.path.exists(csv_path):
    print(f"❌ File not found: {csv_path}")
    exit()

print(f"📂 Loading data from: {csv_path}")
df = pd.read_csv(csv_path)

# Drop non-numeric columns before training
columns_to_drop = ['session', 'file', 'timestamp']
df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])

# Separate features and labels
X = df.drop(columns=['label'])
y = df['label']

# --- 2. Split Data ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# --- 3. Train Models ---
models = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel='rbf', probability=True, random_state=42),
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42)
}

best_model = None
best_accuracy = 0

for name, model in models.items():
    print(f"\n🧠 Training: {name}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"\n📊 Classification Report for {name}:")
    print(classification_report(y_test, y_pred))

    acc = model.score(X_test, y_test)
    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_model_name = name
        best_y_pred = y_pred  # Store predictions

    # Plot confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Not Stressed', 'Stressed'],
                yticklabels=['Not Stressed', 'Stressed'])
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()

# --- 4. Save Best Model ---
if best_model:
    model_filename = 'stress_classifier.pkl'
    joblib.dump(best_model, model_filename)
    print(f"\n✅ Best model ({best_model_name}) saved to: {model_filename}")
else:
    print("\n⚠️ No model was trained successfully.")
