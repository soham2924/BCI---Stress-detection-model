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

# Reshape for CNN-LSTM: (samples, timesteps, features)
X_train_cnnlstm = np.expand_dims(X_train.values, axis=1)
X_test_cnnlstm = np.expand_dims(X_test.values, axis=1)

# --- 3. Model 1: Dense Deep Neural Network ---
print("\n🔵 Training Dense Neural Network...")
dense_model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(X.shape[1],)),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

dense_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history_dense = dense_model.fit(X_train, y_train, epochs=30, batch_size=16, validation_split=0.1)

# --- 4. Model 2: CNN-LSTM Model ---
print("\n🟠 Training CNN-LSTM Model...")
cnn_lstm_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1, X.shape[1])),  # Input shape
    tf.keras.layers.Conv1D(filters=32, kernel_size=1, activation='relu'),  # kernel size 1
    tf.keras.layers.LSTM(64, activation='tanh'),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

cnn_lstm_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history_cnnlstm = cnn_lstm_model.fit(X_train_cnnlstm, y_train, epochs=30, batch_size=16, validation_split=0.1)


# --- 5. Evaluate Models ---

def evaluate_model(model, X_data, y_data, name="Model"):
    y_pred_prob = model.predict(X_data)
    y_pred = (y_pred_prob > 0.5).astype(int)

    print(f"\n📊 Classification Report for {name}:")
    print(classification_report(y_data, y_pred))

    cm = confusion_matrix(y_data, y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Not Stressed', 'Stressed'],
                yticklabels=['Not Stressed', 'Stressed'])
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()

    predictions = model.predict(X_data).flatten()
    fpr, tpr, _ = roc_curve(y_data, predictions)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {name}')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()

    return roc_auc

# Evaluate Dense model
auc_dense = evaluate_model(dense_model, X_test, y_test, name="Dense Neural Network")

# Evaluate CNN-LSTM model
auc_cnnlstm = evaluate_model(cnn_lstm_model, X_test_cnnlstm, y_test, name="CNN-LSTM Model")

# --- 6. Save Best Model ---
if auc_dense > auc_cnnlstm:
    best_model = dense_model
    best_name = "Dense Neural Network"
    best_X_test = X_test
else:
    best_model = cnn_lstm_model
    best_name = "CNN-LSTM Model"
    best_X_test = X_test_cnnlstm

best_model.save("best_stress_model.h5")
print(f"\n✅ Best model ({best_name}) saved to 'best_stress_model.h5'")

# --- 7. Save Segment Predictions ---
print("\n📁 Saving segment-level predictions to segment_predictions.csv...")
best_pred = (best_model.predict(best_X_test) > 0.5).astype(int)
stress_index = X_test['beta/alpha'].values if 'beta/alpha' in X_test.columns else np.zeros_like(y_test)

df_pred = pd.DataFrame({
    'timestamp': time_test,
    'stress_index': stress_index,
    'predicted_label': best_pred.flatten()
})
df_pred.to_csv("segment_predictions.csv", index=False)
print("✅ segment_predictions.csv created.")
