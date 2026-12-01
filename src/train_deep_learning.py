
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

# Load processed data
train = pd.read_csv(BASE_DIR / "data/processed/train_processed.csv")
test = pd.read_csv(BASE_DIR / "data/processed/test_processed.csv")


# Separate features and target
target_column = "readiness_status"

y_train = train[target_column]
y_test = test[target_column]

# Keep only numerical columns (automatically excludes asset IDs)
X_train = train.drop(columns=[target_column]).select_dtypes(
    include=np.number
).astype("float32")

X_test = test[X_train.columns].astype("float32")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)


# Convert target labels into numbers
classes = sorted(y_train.unique())
class_to_number = {label: i for i, label in enumerate(classes)}

y_train = y_train.map(class_to_number).astype("int32")
y_test = y_test.map(class_to_number).astype("int32")

# Build neural network
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(len(classes), activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# Evaluate model
predictions = np.argmax(model.predict(X_test), axis=1)

accuracy = accuracy_score(y_test, predictions)

print("\nDeep Learning Model Results")
print("Accuracy:", round(accuracy, 4))
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Save model and class mapping
model.save(BASE_DIR / "models/deep_learning_model.keras")
joblib.dump(classes, BASE_DIR / "models/deep_learning_classes.joblib")

print("\nModel saved successfully!")
