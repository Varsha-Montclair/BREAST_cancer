import os
import zipfile
import pandas as pd
import cv2
import matplotlib
matplotlib.use('TkAgg') # Ensures the image windows pop up properly on Mac
import matplotlib.pyplot as plt
import hashlib
import imagehash
from PIL import Image
from collections import Counter, defaultdict

# ==========================================
# 1. UNZIP THE DATA
# ==========================================
print("1. Unzipping data...")
zip_file_name = 'BUSI.zip'
extract_folder = 'busi_data'

if not os.path.exists(extract_folder):
    with zipfile.ZipFile(zip_file_name, 'r') as zip_ref:
        zip_ref.extractall(extract_folder)

images_dir = None
labels_dir = None
for root, dirs, files in os.walk(extract_folder):
    if root.endswith('images') and '__MACOSX' not in root:
        images_dir = root
    elif root.endswith('labels') and '__MACOSX' not in root:
        labels_dir = root

print(f"Images found at: {images_dir}")
print(f"Labels found at: {labels_dir}")

# ==========================================
# 2. LOAD AND VISUALIZE THE MASK
# ==========================================
image_files = [f for f in os.listdir(images_dir) if f.startswith('benign') and not f.startswith('._')]
sample_img_name = image_files[0]

image_path = os.path.join(images_dir, sample_img_name)
mask_path = os.path.join(labels_dir, sample_img_name)

print(f"\n2. Loading {sample_img_name}...")

image = cv2.imread(image_path)
mask = cv2.imread(mask_path, 0) 

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
axes[0].set_title(f"Original Image\n{sample_img_name}")
axes[0].axis('off')
axes[1].imshow(mask * 255, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Segmentation Mask")
axes[1].axis('off')
plt.tight_layout()
plt.show(block=True) 

# ==========================================
# 3. INSPECTING DATA (Sizes, Masks, Exact Duplicates)
# ==========================================
print("\n3. Inspecting data (Sizes, Missing Masks, and Exact Duplicates)...")
data = []
image_sizes = []
hashes = defaultdict(list)

for filename in os.listdir(images_dir):
    if filename.endswith(('.png', '.jpg')) and not filename.startswith('._'):
        if filename.startswith('benign'):
            label = 'Benign'
        elif filename.startswith('malignant'):
            label = 'Malignant'
        else:
            continue

        img_path = os.path.join(images_dir, filename)

        img = cv2.imread(img_path)
        if img is not None:
            height, width = img.shape[:2]
            image_sizes.append(f"{width}x{height}")

            with open(img_path, "rb") as f:
                file_hash = hashlib.md5(f.read()).hexdigest()
                hashes[file_hash].append(filename)

        mask_exists = os.path.exists(os.path.join(labels_dir, filename))

        data.append({
            'Filename': filename,
            'Label': label,
            'Dataset': 'BUSI',
            'Has_Mask': mask_exists
        })

print(f"\nImage Sizes found: {Counter(image_sizes).most_common(5)}")

exact_duplicate_groups = {k: v for k, v in hashes.items() if len(v) > 1}
print(f"Found {len(exact_duplicate_groups)} groups of exact duplicate images.")
for hash_val, file_list in exact_duplicate_groups.items():
    print(f"Duplicate group found! These files are identical: {file_list}")

df = pd.DataFrame(data)
if len(df[df['Has_Mask'] == False]) > 0:
    print(f"Warning: Dropped images with no mask.")
    df = df[df['Has_Mask'] == True]

# ==========================================
# 4. SHOWING THE EXACT DUPLICATE IMAGES
# ==========================================
print("\n4. Showing the exact duplicate images side-by-side...")
img1 = cv2.imread(os.path.join(images_dir, 'benign_433.png'))
img2 = cv2.imread(os.path.join(images_dir, 'malignant_145.png'))

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
axes[0].set_title("benign_433.png")
axes[0].axis('off')
axes[1].imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))
axes[1].set_title("malignant_145.png")
axes[1].axis('off')
plt.tight_layout()
plt.show(block=True) 

# ==========================================
# 5. PERCEPTUAL HASHING (Near-Duplicates)
# ==========================================
print("\n5. Calculating perceptual hashes for all images...")
phash_dict = defaultdict(list)
for filename in df['Filename']:
    img_path = os.path.join(images_dir, filename)
    try:
        with Image.open(img_path) as img:
            phash = imagehash.phash(img, hash_size=8)
            phash_dict[str(phash)].append(filename)
    except Exception as e:
        print(f"Error reading {filename}: {e}")

print("\nComparing hashes to find near-duplicates...")
unique_hashes = list(phash_dict.keys())
near_duplicate_groups = []

for i in range(len(unique_hashes)):
    for j in range(i + 1, len(unique_hashes)):
        hash1 = imagehash.hex_to_hash(unique_hashes[i])
        hash2 = imagehash.hex_to_hash(unique_hashes[j])
        distance = hash1 - hash2

        if distance <= 5:  
            group = phash_dict[unique_hashes[i]] + phash_dict[unique_hashes[j]]
            near_duplicate_groups.append(group)

if near_duplicate_groups:
    print(f"\nFound {len(near_duplicate_groups)} potential near-duplicate groups.")
    for idx, group in enumerate(near_duplicate_groups):
        labels = df[df['Filename'].isin(group)]['Label'].unique()
        if len(labels) > 1:
            print(f"   WARNING: Group {idx+1} has Conflicting labels! {group}")
else:
    print("\nNo near-duplicates found. The dataset is very clean!")

# ==========================================
# 6. SHOWING THE 4 CONFLICTING GROUPS
# ==========================================
print("\n6. Showing the 4 conflicting groups visually...")
conflict_groups = [
    ['benign_406.png', 'malignant_94.png'],
    ['benign_333.png', 'malignant_77.png'],
    ['malignant_52.png', 'benign_85.png', 'benign_164.png'],
    ['benign_131.png', 'benign_42.png', 'malignant_51.png']
]

for i, group in enumerate(conflict_groups):
    fig, axes = plt.subplots(1, len(group), figsize=(15, 5))
    fig.suptitle(f"Group {i+1}: Conflicting Labels", fontsize=16)

    for j, filename in enumerate(group):
        label = "Benign" if filename.startswith('benign') else "Malignant"
        img_path = os.path.join(images_dir, filename)
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        axes[j].imshow(img_rgb)
        axes[j].set_title(f"{filename}\n(Labeled: {label})", color='red')
        axes[j].axis('off')

    plt.tight_layout()
    plt.show(block=True)

# ==========================================
# 7. REMOVING LABEL CONFLICTS (Cleaning the data)
# ==========================================
print("\n7. Removing label conflicts...")
conflicting_files = []

# Check exact duplicates
for hash_val, file_list in exact_duplicate_groups.items():
    labels_in_group = []
    for f in file_list:
        for item in data:
            if item['Filename'] == f:
                labels_in_group.append(item['Label'])
                break

    if len(set(labels_in_group)) > 1:
        print(f"Deleting exact conflicting images: {file_list}")
        conflicting_files.extend(file_list)

# Add the 9 near-duplicate conflicts (keeping only benign_333 as per professor)
near_dup_conflicts = [
    'benign_406.png', 'malignant_94.png',
    'malignant_77.png', # (Keeps benign_333)
    'malignant_52.png', 'benign_85.png', 'benign_164.png',
    'benign_131.png', 'benign_42.png', 'malignant_51.png'
]
conflicting_files.extend(near_dup_conflicts)
conflicting_files.extend(['benign_433.png', 'malignant_145.png'])

data = [item for item in data if item['Filename'] not in conflicting_files]
print(f"Removed {len(conflicting_files)} images due to conflicting labels.")
df = pd.DataFrame(data)
print(f"Remaining clean images: {len(df)}")

#final audit 
import numpy as np
import pandas as pd
import os

print("\n1. Loading the dataset...")
# Assuming 'df' and 'near_duplicate_groups' exist from your previous code blocks.

print("\n2. Processing the conflicting groups...")

# We know the exact list of all 10 images from the 4 conflicting groups
conflicting_images = [
    'benign_406.png', 'malignant_94.png',   # Group 27
    'benign_333.png', 'malignant_77.png',   # Group 41
    'malignant_52.png', 'benign_85.png', 'benign_164.png', # Group 57
    'benign_131.png', 'benign_42.png', 'malignant_51.png'  # Group 60
]

# We keep benign_333, delete the rest
files_to_delete = [f for f in conflicting_images if f != 'benign_333.png']

# ADDING THE 2 MD5 DUPLICATES TO THE DELETE LIST
files_to_delete.extend(['benign_433.png', 'malignant_145.png'])

# Remove them from the dataframe
df_clean = df[~df['Filename'].isin(files_to_delete)].copy()
print(f"Removed {len(files_to_delete)} images (9 conflicts + 2 MD5 duplicates).")
print(f"Remaining images: {len(df_clean)}")

print("\n3. Splitting data (keeping the other 81 groups together)...")

# Filter out the 4 conflicting groups so we don't group them again
valid_duplicate_groups = []
for group in near_duplicate_groups:
    # If the group contains any of our conflicting images, skip it
    if any(f in conflicting_images for f in group):
        continue
    valid_duplicate_groups.append(group)

# Initialize Group_ID as the filename
df_clean['Group_ID'] = df_clean['Filename']

# Assign group IDs for the remaining 81 near-duplicate groups
for i, group in enumerate(valid_duplicate_groups):
    group_id = f"group_{i}"
    df_clean.loc[df_clean['Filename'].isin(group), 'Group_ID'] = group_id

# Split by unique groups
unique_groups = df_clean['Group_ID'].unique()
np.random.seed(42)
np.random.shuffle(unique_groups)

total_groups = len(unique_groups)
train_end = int(total_groups * 0.70)
val_end = int(total_groups * 0.85)

train_groups = unique_groups[:train_end]
val_groups = unique_groups[train_end:val_end]
test_groups = unique_groups[val_end:]

def assign_split(group):
    if group in train_groups: return 'Train'
    elif group in val_groups: return 'Validation'
    else: return 'Test'

df_clean['Split'] = df_clean['Group_ID'].apply(assign_split)

# =========================================================
# SAVE TO YOUR LOCAL MAC FOLDER
# =========================================================
final_df = df_clean[['Filename', 'Label', 'Dataset', 'Split']].sort_values(by='Filename')
csv_filename = 'BUSI_dataset_audit_FINAL.csv'

# Save to the current folder on your Mac
final_df.to_csv(csv_filename, index=False)

print("\n--- SUCCESS ---")
print(f"Total images remaining: {len(final_df)}")
print(f"Benign: {len(final_df[final_df['Label'] == 'Benign'])} | Malignant: {len(final_df[final_df['Label'] == 'Malignant'])}")
print(f"Train: {len(final_df[final_df['Split'] == 'Train'])}")
print(f"Validation: {len(final_df[final_df['Split'] == 'Validation'])}")
print(f"Test: {len(final_df[final_df['Split'] == 'Test'])}")

print(f"\nCSV '{csv_filename}' has been saved to your VS Code folder.")

# Show the first 5 rows in the terminal instead of 'display()'
print("\nPreview of the first 5 rows:")
print(final_df.head())

#resnet18 baseline model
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

# ==========================================
# 1. UNZIP AND LOAD YOUR EXISTING CSV
# ==========================================
print("1. Setting up data...")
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

csv_file = 'BUSI_dataset_audit_FINAL.csv'
df = pd.read_csv(csv_file)
print(f"Loaded {len(df)} images from your CSV.")

# ==========================================
# 2. DATALOADERS & AUGMENTATION
# ==========================================
class BUSIDataset(Dataset):
    def __init__(self, dataframe, images_dir, transform=None):
        self.data = dataframe.reset_index(drop=True)
        self.images_dir = images_dir
        self.transform = transform
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        img_name = self.data.loc[idx, 'Filename']
        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        label = 0 if self.data.loc[idx, 'Label'] == 'Benign' else 1
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.float32)

# Training Augmentation
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
# No Augmentation for Validation/Test
val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_df = df[df['Split'] == 'Train']
val_df = df[df['Split'] == 'Validation']
test_df = df[df['Split'] == 'Test']

train_dataset = BUSIDataset(train_df, images_dir, transform=train_transform)
val_dataset = BUSIDataset(val_df, images_dir, transform=val_test_transform)
test_dataset = BUSIDataset(test_df, images_dir, transform=val_test_transform)

# Handle Class Imbalance (Weighted Sampler)
train_labels = [0 if l == 'Benign' else 1 for l in train_df['Label']]
class_counts = np.bincount(train_labels)
class_weights = 1. / class_counts
sample_weights = [class_weights[label] for label in train_labels]
sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=32, sampler=sampler)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# ==========================================
# 3. MODEL SETUP (ResNet18)
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = models.resnet18(pretrained=True)
for param in model.parameters():
    param.requires_grad = False
num_ftrs = model.fc.in_features
model.fc = nn.Sequential(nn.Linear(num_ftrs, 1), nn.Sigmoid())
model = model.to(device)

criterion = nn.BCELoss()
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

# ==========================================
# 4. TRAINING (200 EPOCHS + EARLY STOPPING)
# ==========================================
epochs = 200
patience = 10 
best_val_loss = float('inf')
epochs_no_improve = 0
best_model_weights = None
train_losses, val_losses = [], []

print(f"\n2. Starting training (up to {epochs} epochs with Early Stopping)...")

for epoch in range(epochs):
    # Train Phase
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device).unsqueeze(1)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
    train_losses.append(running_loss / len(train_dataset))
    
    # Validation Phase
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device).unsqueeze(1)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
    val_loss = val_loss / len(val_dataset)
    val_losses.append(val_loss)
    
    # Early Stopping Logic
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_no_improve = 0
        best_model_weights = model.state_dict().copy()
        print(f"Epoch {epoch+1} | Train Loss: {train_losses[-1]:.4f} | New Best Val Loss: {val_loss:.4f}")
    else:
        epochs_no_improve += 1
        print(f"Epoch {epoch+1} | Train Loss: {train_losses[-1]:.4f} | Val Loss: {val_loss:.4f} | No improvement ({epochs_no_improve}/{patience})")
    
    if epochs_no_improve >= patience:
        print(f"\nEarly stopping triggered at epoch {epoch+1}.")
        break

# Load best weights and SAVE the model
model.load_state_dict(best_model_weights)
torch.save(model.state_dict(), 'resnet18_best.pth')
print("\nModel saved as 'resnet18_best.pth'.")

# Plot Learning Curves
plt.figure(figsize=(8, 4))
plt.plot(train_losses, label='Train Loss', color='blue')
plt.plot(val_losses, label='Validation Loss', color='red')
plt.title("ResNet18 Learning Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show(block=True)

# ==========================================
# 5. EVALUATION ON TEST SET
# ==========================================
print("\n3. Evaluating on the hidden Test Set...")
model.eval()
y_true, y_pred_probs = [], []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images).cpu().numpy()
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

print("\n--- FINAL TEST RESULTS (ResNet18 Baseline) ---")
print(f"Confusion Matrix:\n{cm}")
print(f"AUROC:       {auroc:.4f}")
print(f"Sensitivity: {sensitivity:.4f} (How many cancers we caught)")
print(f"Specificity: {specificity:.4f} (How many healthy we correctly cleared)")
print(f"F1-Score:    {f1:.4f}")

# Plot Confusion Matrix
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Benign', 'Malignant'], 
            yticklabels=['Benign', 'Malignant'])
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.title('Confusion Matrix - ResNet18')
plt.show(block=True)

