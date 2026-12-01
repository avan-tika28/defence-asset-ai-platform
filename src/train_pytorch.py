
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Project path
BASE_DIR = Path(__file__).resolve().parent.parent

# Load datasets
train = pd.read_csv(BASE_DIR / "data/processed/train_processed.csv")
test = pd.read_csv(BASE_DIR / "data/processed/test_processed.csv")

target = "readiness_status"

# Separate features and labels
y_train = train[target]
y_test = test[target]

X_train = train.drop(columns=[target]).select_dtypes(include=np.number)
X_test = test[X_train.columns]

# Encode labels
classes = sorted(y_train.unique())
label_map = {label: i for i, label in enumerate(classes)}

y_train = y_train.map(label_map)
y_test = y_test.map(label_map)

# Convert to PyTorch tensors
X_train = torch.tensor(X_train.values, dtype=torch.float32)
X_test = torch.tensor(X_test.values, dtype=torch.float32)

y_train = torch.tensor(y_train.values, dtype=torch.long)
y_test = torch.tensor(y_test.values, dtype=torch.long)

# DataLoader
dataset = TensorDataset(X_train, y_train)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# Build neural network
class DefenceNet(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_size)
        )

    def forward(self, x):
        return self.network(x)

model = DefenceNet(X_train.shape[1], len(classes))

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training
for epoch in range(30):
    model.train()
    total_loss = 0

    for features, labels in loader:
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch + 1}/30 - Loss: {total_loss / len(loader):.4f}")

# Evaluation
model.eval()
with torch.no_grad():
    outputs = model(X_test)
    predictions = torch.argmax(outputs, dim=1).numpy()

accuracy = accuracy_score(y_test.numpy(), predictions)

print("\nPyTorch Model Results")
print("Accuracy:", round(accuracy, 4))
print("\nClassification Report:")
print(classification_report(
    y_test.numpy(), predictions, zero_division=0
))

# Save model
torch.save(model.state_dict(), BASE_DIR / "models/pytorch_model.pth")
joblib.dump(classes, BASE_DIR / "models/pytorch_classes.joblib")

print("\nPyTorch model saved successfully!")
