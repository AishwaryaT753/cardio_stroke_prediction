import pandas as pd
import numpy as np
import joblib
import os

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow import keras
from tensorflow.keras import layers

# ================= LOAD DATA =================
df = pd.read_csv("healthcare-dataset-stroke-data.csv")

df['bmi'] = df['bmi'].fillna(df['bmi'].mean())
df.drop(columns=['id'], inplace=True)

# ================= ENCODE CATEGORICAL COLUMNS =================
encoders = {}
cat_cols = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df.drop(columns=['stroke'])
y = df['stroke']

# ================= TRAIN TEST SPLIT =================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ================= SCALING =================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ================= CLASS WEIGHT =================
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}

# ================= BUILD MODEL =================
model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(16, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ================= TRAIN =================
model.fit(
    X_train, y_train,
    epochs=25,
    batch_size=32,
    validation_split=0.2,
    class_weight=class_weight_dict,
    verbose=1
)

# ================= EVALUATION =================
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print("Test Accuracy:", acc)

y_pred = (model.predict(X_test) > 0.5).astype(int)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ================= SAVE =================
model.save("stroke_prediction_model.h5")
joblib.dump(scaler, "models/scaler.pkl")

os.makedirs("models", exist_ok=True)
joblib.dump(encoders, "models/encoders.pkl")

print("Model, scaler, encoders saved successfully!")