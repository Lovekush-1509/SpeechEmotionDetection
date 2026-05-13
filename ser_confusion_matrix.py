# ser_metrics.py

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
from model import SER_CNN
from dataset import SERDataset
from utils import prepare_data

# ----------------------------
# DEVICE
# ----------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------
# LOAD DATA
# ----------------------------
dataset_path = "dataset"
_, _, X_test, _, _, y_test, label_encoder = prepare_data(dataset_path)
test_dataset = SERDataset(dataset_path, X_test, y_test)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# ----------------------------
# LOAD MODEL
# ----------------------------
model = SER_CNN(num_classes=len(label_encoder.classes_)).to(DEVICE)
model.load_state_dict(torch.load("best_model.pth"))
model.eval()

# ----------------------------
# PREDICTIONS
# ----------------------------
all_preds = []
all_labels = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# ----------------------------
# CONFUSION MATRIX
# ----------------------------
cm = confusion_matrix(all_labels, all_preds)
print("Confusion Matrix:")
print(cm)

# ----------------------------
# CLASSIFICATION METRICS
# ----------------------------
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=label_encoder.classes_))