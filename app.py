import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import os

# --- 1. HARDWARE DIAGNOSTIC ---
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"✅ GPU Detected: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("⚠️ WARNING: GPU not detected by PyTorch.")

# --- 2. DATA PREPARATION ---
# Added slight random rotation to make it robust against sloppy handwriting
transform = transforms.Compose([
    transforms.Resize((32, 32)), 
    transforms.RandomRotation(10), # New: Helps with real-world document scanning
    transforms.Grayscale(num_output_channels=1), 
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)) 
])

data_dir = './b' 

print("\nLoading dataset...")
full_dataset = datasets.ImageFolder(root=data_dir, transform=transform)
num_classes = len(full_dataset.classes)
print(f"Found {len(full_dataset)} images across {num_classes} classes.")

# 80/20 Train-Validation Split
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size

# Set a manual seed so the split is consistent every time you run it
generator = torch.Generator().manual_seed(42) 
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=generator)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

# --- 3. UPGRADED MODEL ARCHITECTURE ---
class GurmukhiNetPro(nn.Module):
    def __init__(self, num_classes):
        super(GurmukhiNetPro, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), # New: Stabilizes training
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), # New: Stabilizes training
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256), # Upgraded capacity
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5), 
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

model = GurmukhiNetPro(num_classes).to(device)

# --- 4. TRAINING SETUP ---
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# New: Reduces learning rate if validation loss stops improving
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)

epochs = 15
best_val_acc = 0.0
save_path = "gurmukhi_classifier_v2.pth"

# --- 5. TRAINING & VALIDATION LOOP ---
print(f"\nStarting training on {device}...")

for epoch in range(epochs):
    # -- Training Phase --
    model.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        _, predicted = torch.max(outputs.data, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()
        
    train_loss = running_loss / len(train_loader)
    train_acc = 100 * correct_train / total_train

    # -- Validation Phase --
    model.eval() # Turn off Dropout and BatchNorm updates
    val_loss = 0.0
    correct_val = 0
    total_val = 0
    
    with torch.no_grad(): # Don't track gradients (saves memory & speeds up)
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_val += labels.size(0)
            correct_val += (predicted == labels).sum().item()
            
    val_loss = val_loss / len(val_loader)
    val_acc = 100 * correct_val / total_val

    # Update Learning Rate Scheduler
    scheduler.step(val_loss)

    print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

    # -- Save Best Model Logic --
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), save_path)
        print(f"   🌟 New best model saved! (Val Acc: {val_acc:.2f}%)")

print(f"\nTraining complete! Best model is locked and saved to {save_path}")