import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# CNN Backbone for Feature Extraction
class CNNBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Use pretrained ResNet as backbone (frozen)
        try:
            self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            print("✅ Using pretrained ResNet50 weights")
        except Exception as e:
            print(f"⚠️ Error downloading pretrained weights: {e}")
            print("🔄 Using random weights - this will reduce accuracy")
            self.backbone = models.resnet50(weights=None)
        
        # Remove the final classification layer
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])
        
        # Freeze backbone parameters initially
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        # Additional convolution layers for fine-tuning
        self.conv_layers = nn.Sequential(
            nn.Conv2d(2048, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1)
        )
        
    def forward(self, x):
        # Extract features using CNN backbone
        features = self.backbone(x)  # (B, 2048, 7, 7)
        features = self.conv_layers(features)  # (B, 128, 7, 7)
        return features

# Transformer for Global Dependencies
class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim=128, n_heads=8, n_layers=4, dropout=0.1):
        super().__init__()
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.pos_embedding = nn.Parameter(torch.randn(1, 49, embed_dim))  # 7x7 = 49 patches
        
    def forward(self, x):
        B, C, H, W = x.shape
        
        # Reshape to sequence of patches
        x = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        
        # Add positional encoding
        x = x + self.pos_embedding
        
        # Apply transformer
        x = self.transformer(x)  # (B, H*W, C)
        
        return x

# Hybrid CNN-Transformer Model
class HybridCNNTransformer(nn.Module):
    def __init__(self, n_classes=6, embed_dim=128, n_heads=8, n_layers=4, dropout=0.1):
        super().__init__()
        
        self.cnn_backbone = CNNBackbone()
        self.transformer = TransformerEncoder(embed_dim, n_heads, n_layers, dropout)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, n_classes)
        )
        
        # Global average pooling token
        self.global_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        
    def forward(self, x):
        # Extract spatial features using CNN
        cnn_features = self.cnn_backbone(x)  # (B, 128, 7, 7)
        
        # Process with Transformer for global dependencies
        transformer_features = self.transformer(cnn_features)  # (B, 49, 128)
        
        # Add global token for classification
        B = transformer_features.shape[0]
        global_token = self.global_token.expand(B, -1, -1)
        
        # Concatenate global token with patch features
        combined = torch.cat([global_token, transformer_features], dim=1)
        
        # Use global token for classification
        global_features = combined[:, 0]  # (B, embed_dim)
        
        # Classification
        output = self.classifier(global_features)
        
        return output

# Dataset paths
train_dir = "train"
valid_dir = "valid"
test_dir = "test"

def train_hybrid_model():
    print("=" * 80)
    print("HYBRID CNN-TRANSFORMER FOR DOG SKIN DISEASE DETECTION")
    print("=" * 80)
    print("CNN for spatial features + Transformer for global dependencies")
    print("=" * 80)
    
    # Data augmentation and preprocessing
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    transform_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    print("Loading datasets...")
    train_dataset = datasets.ImageFolder(train_dir, transform=transform_train)
    valid_dataset = datasets.ImageFolder(valid_dir, transform=transform_val)
    test_dataset = datasets.ImageFolder(test_dir, transform=transform_val)
    
    # Create data loaders
    BATCH_SIZE = 12  # Smaller batch for hybrid model
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Class information
    class_names = train_dataset.classes
    num_classes = len(class_names)
    
    print(f"Dataset loaded:")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(valid_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Number of classes: {num_classes}")
    print(f"Class names: {class_names}")
    
    # Initialize Hybrid model
    print("\nInitializing Hybrid CNN-Transformer model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = HybridCNNTransformer(
        n_classes=num_classes,
        embed_dim=128,
        n_heads=8,
        n_layers=4,
        dropout=0.1
    )
    
    model = model.to(device)
    
    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss function and optimizer with better hyperparameters
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW([
        {'params': model.cnn_backbone.conv_layers.parameters(), 'lr': 1e-3},
        {'params': model.transformer.parameters(), 'lr': 5e-4},
        {'params': model.classifier.parameters(), 'lr': 1e-3}
    ], weight_decay=0.01)
    
    # Better learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3, verbose=True
    )
    
    # Training function
    def train_epoch(model, loader, criterion, optimizer):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(loader, desc="Training")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({'loss': loss.item(), 'acc': 100.*correct/total})
        
        epoch_loss = running_loss / len(loader)
        epoch_acc = 100 * correct / total
        return epoch_loss, epoch_acc
    
    # Validation function
    def validate_epoch(model, loader, criterion):
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(loader)
        epoch_acc = 100 * correct / total
        return epoch_loss, epoch_acc
    
    # Training loop with progressive unfreezing
    print("\nStarting training...")
    epochs = 30
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    best_val_acc = 0
    patience_counter = 0
    early_stop_patience = 8
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        print("-" * 60)
        
        # Progressive unfreezing: unfreeze some backbone layers after epoch 10
        if epoch == 10:
            print("🔄 Unfreezing last ResNet block...")
            for param in model.cnn_backbone.backbone[-2:].parameters():
                param.requires_grad = True
            # Add new optimizer parameters for unfrozen layers
            optimizer.add_param_group({
                'params': model.cnn_backbone.backbone[-2:].parameters(), 
                'lr': 1e-4
            })
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
        
        # Validate
        val_loss, val_acc = validate_epoch(model, valid_loader, criterion)
        
        # Update learning rate based on validation accuracy
        scheduler.step(val_acc)
        
        # Save metrics
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_hybrid_model.pth")
            patience_counter = 0
            print(f"🏆 New best model! Val Acc: {val_acc:.2f}%")
        else:
            patience_counter += 1
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"Best Val Acc: {best_val_acc:.2f}%")
        
        # Early stopping
        if patience_counter >= early_stop_patience:
            print(f"\n⏹️ Early stopping triggered after {epoch+1} epochs")
            break
    
    # Plot training curves
    plt.figure(figsize=(18, 6))
    
    plt.subplot(1, 3, 1)
    plt.plot(train_accs, label="Train Accuracy", linewidth=2)
    plt.plot(val_accs, label="Validation Accuracy", linewidth=2)
    plt.legend()
    plt.title("Hybrid Model - Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 2)
    plt.plot(train_losses, label="Train Loss", linewidth=2)
    plt.plot(val_losses, label="Validation Loss", linewidth=2)
    plt.legend()
    plt.title("Hybrid Model - Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 3)
    lrs = [scheduler.get_last_lr()[0] for _ in range(len(train_accs))]
    plt.plot(lrs, linewidth=2)
    plt.title("Learning Rate Schedule")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('hybrid_training_curves.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Load best model for evaluation
    model.load_state_dict(torch.load("best_hybrid_model.pth"))
    
    # Test evaluation
    print("\nEvaluating on test set...")
    test_loss, test_acc = validate_epoch(model, test_loader, criterion)
    print(f"Test Accuracy: {test_acc:.2f}%")
    
    # Detailed test evaluation
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Classification report
    print("\nDetailed Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={"size": 12})
    plt.title(f'Hybrid CNN-Transformer Confusion Matrix\nTest Accuracy: {test_acc:.2f}%', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    plt.savefig('hybrid_confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Model architecture summary
    print(f"\n" + "=" * 80)
    print("HYBRID CNN-TRANSFORMER TRAINING COMPLETED!")
    print("=" * 80)
    print("Architecture Summary:")
    print("- CNN Backbone: ResNet50 (frozen) + Custom Conv layers")
    print("- Transformer: Multi-head self-attention (8 heads, 4 layers)")
    print("- Feature Fusion: CNN spatial + Transformer global dependencies")
    print("-" * 80)
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Test Accuracy: {test_acc:.2f}%")
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print("Model saved as: best_hybrid_model.pth")
    print("=" * 80)
    
    return model, test_acc

if __name__ == "__main__":
    model, accuracy = train_hybrid_model()
