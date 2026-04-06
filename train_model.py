import os
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.losses import BinaryFocalCrossentropy
from tensorflow.keras.callbacks import EarlyStopping

# ================= LOAD DATA =================
df = pd.read_csv("healthcare-dataset-stroke-data.csv")

# ================= CLEAN =================
df["bmi"] = df["bmi"].replace("N/A", np.nan).astype(float)
bmi_mean = df["bmi"].mean()
df["bmi"] = df["bmi"].fillna(bmi_mean)

df = df.drop(columns=["id"])

# ================= FEATURE ENGINEERING =================
def add_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    data = dataframe.copy()

    data["age_group"] = pd.cut(
        data["age"],
        bins=[0, 30, 50, 70, 120],
        labels=[0, 1, 2, 3],
        include_lowest=True
    ).astype(int)

    data["high_glucose"] = (data["avg_glucose_level"] >= 140).astype(int)
    data["high_bmi"] = (data["bmi"] >= 30).astype(int)

    data["risk_score"] = (
        data["hypertension"].astype(int)
        + data["heart_disease"].astype(int)
        + (data["avg_glucose_level"] >= 140).astype(int)
        + (data["bmi"] >= 30).astype(int)
        + (data["age"] >= 50).astype(int)
    )
    data["lifestyle_risk"] = (
    (data["avg_glucose_level"] >= 140).astype(int) +
    (data["bmi"] >= 30).astype(int) +
    data["smoking_status"].isin(["smokes"]).astype(int)
    )

    return data

df = add_features(df)

# ================= ENCODE =================
encoders = {}
cat_cols = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# ================= FEATURES =================
feature_columns = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "ever_married",
    "work_type",
    "Residence_type",
    "avg_glucose_level",
    "bmi",
    "smoking_status",
    "age_group",
    "high_glucose",
    "high_bmi",
    "risk_score",
    "lifestyle_risk"
]

X = df[feature_columns]
y = df["stroke"].astype(int)

# ================= SPLIT =================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Before SMOTE class counts:", np.bincount(y_train))

# ================= SMOTE =================
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

print("After SMOTE class counts:", np.bincount(y_train_res))

# ================= SCALE =================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_res)
X_test_scaled = scaler.transform(X_test)

# ================= MODEL =================
model = keras.Sequential([
    layers.Input(shape=(X_train_scaled.shape[1],)),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(64, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=[
        keras.metrics.BinaryAccuracy(name="accuracy"),
        keras.metrics.AUC(name="auc")
    ]
)


early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# ================= TRAIN =================
model.fit(
    X_train_scaled, y_train_res,
    epochs=40,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# ================= TEST =================
y_pred_prob = model.predict(X_test_scaled, verbose=0).ravel()
y_pred = (y_pred_prob >= 0.5).astype(int)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\nPredicted 1 count:", int(np.sum(y_pred)))
print("Actual 1 count:", int(np.sum(y_test)))
print("\n✅ Accuracy:", accuracy)
print("\n📊 Confusion Matrix:\n", cm)
print("\n📋 Report:\n", classification_report(y_test, y_pred, zero_division=0))

# ================= SAVE =================
os.makedirs("models", exist_ok=True)

model.save("stroke_prediction_model.keras")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(encoders, "models/encoders.pkl")
joblib.dump(feature_columns, "models/feature_columns.pkl")
joblib.dump(bmi_mean, "models/bmi_mean.pkl")

print("\n🔥 Model, scaler, encoders, feature columns saved successfully!")