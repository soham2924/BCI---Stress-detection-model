import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- 1. Load Data ---
csv_path = "all_sessions_stress_features.csv"

if not os.path.exists(csv_path):
    print(f"❌ File not found: {csv_path}")
    exit()

print(f"📂 Loading data from: {csv_path}")
df = pd.read_csv(csv_path)

# Drop non-feature columns if present
time_col = df['timestamp'] if 'timestamp' in df.columns else np.arange(len(df))
if 'timestamp' in df.columns:
    df = df.drop(columns=['timestamp'])
if 'session' in df.columns:
    df = df.drop(columns=['session'])
if 'file' in df.columns:
    df = df.drop(columns=['file'])

# Separate features and labels
X = df.drop(columns=['label'])
y = df['label']

# Normalize features
X = (X - X.mean()) / X.std()

# --- 2. Split Data ---
X_train, X_test, y_train, y_test, time_train, time_test = train_test_split(
    X, y, time_col, test_size=0.3, random_state=42, stratify=y
)

# --- 3. Build Deep Learning Model ---
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(X.shape[1],)),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# --- 4. Train Model ---
history = model.fit(X_train, y_train, epochs=30, batch_size=16, validation_split=0.1)

# --- 5. Evaluate Model ---
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(4, 3))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Stressed', 'Stressed'],
            yticklabels=['Not Stressed', 'Stressed'])
plt.title("Deep Learning Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.show()

# --- 6. Save Model ---
model.save("stress_dl_model.h5")
print("✅ Deep learning model saved as stress_dl_model.h5")

# --- 7. Plot ROC Curve ---
predictions = model.predict(X_test).flatten()
fpr, tpr, _ = roc_curve(y_test, predictions)
roc_auc = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# --- 8. Save Segment Predictions ---
print("📁 Saving segment-level predictions to segment_predictions.csv...")
stress_index = X_test['beta/alpha'].values if 'beta/alpha' in X_test.columns else np.zeros_like(y_test)
df_pred = pd.DataFrame({
    'timestamp': time_test,
    'stress_index': stress_index,
    'predicted_label': y_pred.flatten()
})
df_pred.to_csv("segment_predictions.csv", index=False)
print("✅ segment_predictions.csv created.")
