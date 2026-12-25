import os
import zipfile
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score

# 1. SETUP DATA
zip_file_name = 'BUSI.zip'
extract_folder = 'busi_data'
if not os.path.exists(extract_folder):
    with zipfile.ZipFile(zip_file_name, 'r') as zip_ref:
        zip_ref.extractall(extract_folder)

images_dir = None
for root, dirs, files_list in os.walk(extract_folder):
    if root.endswith('images') and '__MACOSX' not in root:
        images_dir = root
        break

df = pd.read_csv('BUSI_dataset_audit_FINAL.csv')
print(f"Loaded {len(df)} images from your CSV.")

class BUSIDataset(Dataset):
    def __init__(self, dataframe, images_dir, transform=None):
        self.data = dataframe.reset_index(drop=True)
        self.images_dir = images_dir
        self.transform = transform
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        img_name = self.data.loc[idx, 'Filename']
        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        label = 0 if self.data.loc[idx, 'Label'] == 'Benign' else 1
        if self.transform: image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.float32)

train_transform = transforms.Compose([
    transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_df = df[df['Split'] == 'Train']
val_df = df[df['Split'] == 'Validation']
test_df = df[df['Split'] == 'Test']

train_dataset = BUSIDataset(train_df, images_dir, train_transform)
val_dataset = BUSIDataset(val_df, images_dir, val_test_transform)
test_dataset = BUSIDataset(test_df, images_dir, val_test_transform)

train_labels = [0 if l == 'Benign' else 1 for l in train_df['Label']]
class_weights = 1. / np.bincount(train_labels)
sample_weights = [class_weights[label] for label in train_labels]
sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=32, sampler=sampler)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 2. MODEL SETUP (EfficientNet-B0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model_eff = models.efficientnet_b0(pretrained=True)
for param in model_eff.parameters(): param.requires_grad = False
for param in model_eff.features[8].parameters(): param.requires_grad = True

num_ftrs = model_eff.classifier[1].in_features
model_eff.classifier = nn.Sequential(nn.Linear(num_ftrs, 1), nn.Sigmoid())
model_eff = model_eff.to(device)

criterion = nn.BCELoss()
optimizer_eff = optim.Adam(filter(lambda p: p.requires_grad, model_eff.parameters()), lr=0.0001)

# 3. TRAINING (200 Epochs + Early Stopping)
epochs, patience = 200, 10
best_val_loss, epochs_no_improve, best_weights = float('inf'), 0, None
train_losses, val_losses = [], []

print(f"Starting EfficientNet-B0 training (up to {epochs} epochs)...")

for epoch in range(epochs):
    model_eff.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device).unsqueeze(1)
        optimizer_eff.zero_grad()
        loss = criterion(model_eff(images), labels)
        loss.backward()
        optimizer_eff.step()
        running_loss += loss.item() * images.size(0)
    train_losses.append(running_loss / len(train_dataset))

    model_eff.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device).unsqueeze(1)
            val_loss += criterion(model_eff(images), labels).item() * images.size(0)
    val_loss /= len(val_dataset)
    val_losses.append(val_loss)

    if val_loss < best_val_loss:
        best_val_loss, epochs_no_improve, best_weights = val_loss, 0, model_eff.state_dict().copy()
        print(f"Epoch {epoch+1} | Train Loss: {train_losses[-1]:.4f} | New Best Val Loss: {val_loss:.4f}")
    else:
        epochs_no_improve += 1
        print(f"Epoch {epoch+1} | Train Loss: {train_losses[-1]:.4f} | Val Loss: {val_loss:.4f} | No improvement ({epochs_no_improve}/{patience})")
    if epochs_no_improve >= patience:
        print(f"\nEarly stopping triggered after {epoch+1} epochs.")
        break

model_eff.load_state_dict(best_weights)
torch.save(model_eff.state_dict(), 'efficientnet_best.pth')
print("EfficientNet-B0 saved as 'efficientnet_best.pth'!")

plt.figure(figsize=(8, 4))
plt.plot(train_losses, label='Train Loss', color='blue')
plt.plot(val_losses, label='Validation Loss', color='red')
plt.title("EfficientNet-B0 Learning Curve")
plt.legend()
plt.show(block=True)

# 4. EVALUATION
model_eff.eval()
y_true, y_pred_probs = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model_eff(images).cpu().numpy()
        y_true.extend(labels.numpy())
        y_pred_probs.extend(outputs.flatten())

y_true = np.array(y_true)
y_pred_probs = np.array(y_pred_probs)
y_pred_labels = (y_pred_probs > 0.5).astype(int)

cm = confusion_matrix(y_true, y_pred_labels)
tn, fp, fn, tp = cm.ravel()
auroc = roc_auc_score(y_true, y_pred_probs)
sensitivity = tp / (tp + fn)
specificity = tn / (tn + fp)
f1 = f1_score(y_true, y_pred_labels)

print("\n--- FINAL TEST RESULTS (EfficientNet-B0) ---")
print(f"Confusion Matrix:\n{cm}")
print(f"AUROC: {auroc:.4f}")
print(f"Sensitivity: {sensitivity:.4f}")
print(f"Specificity: {specificity:.4f}")
print(f"F1-Score: {f1:.4f}")

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
            xticklabels=['Benign', 'Malignant'], yticklabels=['Benign', 'Malignant'])
plt.ylabel('Actual Label'); plt.xlabel('Predicted Label')
plt.title('Confusion Matrix - EfficientNet-B0')
plt.show(block=True)