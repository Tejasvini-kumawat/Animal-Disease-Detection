import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from PIL import Image
import cv2
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Dataset paths
train_dir = "train"
valid_dir = "valid"
test_dir = "test"

def extract_features(image_path, size=(64, 64)):
    """Extract features from image using multiple methods"""
    try:
        # Load and resize image
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        img = cv2.resize(img, size)
        
        # Convert to different color spaces
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Extract features
        features = []
        
        # 1. Histogram features (RGB)
        for i in range(3):
            hist = cv2.calcHist([img], [i], None, [32], [0, 256])
            features.extend(hist.flatten())
        
        # 2. Histogram features (HSV)
        for i in range(3):
            hist = cv2.calcHist([hsv], [i], None, [16], [0, 256])
            features.extend(hist.flatten())
        
        # 3. Gray scale histogram
        hist_gray = cv2.calcHist([gray], [0], None, [32], [0, 256])
        features.extend(hist_gray.flatten())
        
        # 4. Texture features (LBP-like)
        # Simple texture features using standard deviation
        features.append(np.std(gray))
        features.append(np.mean(gray))
        
        # 5. Edge features
        edges = cv2.Canny(gray, 50, 150)
        features.append(np.sum(edges > 0) / (size[0] * size[1]))
        
        # 6. Statistical features
        features.append(np.var(gray))
        features.append(np.max(gray))
        features.append(np.min(gray))
        
        return np.array(features, dtype=np.float32)
    
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

def load_dataset(data_dir):
    """Load dataset and extract features"""
    X = []
    y = []
    class_names = []
    
    if not os.path.exists(data_dir):
        print(f"Directory {data_dir} does not exist!")
        return X, y, class_names
    
    # Get class names
    class_names = sorted([d for d in os.listdir(data_dir) 
                          if os.path.isdir(os.path.join(data_dir, d))])
    
    print(f"Loading data from {data_dir}...")
    print(f"Classes found: {class_names}")
    
    for class_idx, class_name in enumerate(class_names):
        class_path = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_path):
            continue
            
        print(f"Processing {class_name}...")
        image_files = [f for f in os.listdir(class_path) 
                       if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        for img_file in tqdm(image_files, desc=f"{class_name}"):
            img_path = os.path.join(class_path, img_file)
            features = extract_features(img_path)
            
            if features is not None:
                X.append(features)
                y.append(class_idx)
    
    return np.array(X), np.array(y), class_names

def train_svm_classifier():
    """Train SVM classifier and evaluate performance"""
    
    print("=" * 60)
    print("SVM CLASSIFIER FOR DOG SKIN DISEASE DETECTION")
    print("=" * 60)
    
    # Load datasets
    print("\n1. Loading training data...")
    X_train, y_train, class_names = load_dataset(train_dir)
    
    print("\n2. Loading validation data...")
    X_val, y_val, _ = load_dataset(valid_dir)
    
    print("\n3. Loading test data...")
    X_test, y_test, _ = load_dataset(test_dir)
    
    if len(X_train) == 0 or len(X_test) == 0:
        print("No data found! Please check dataset directories.")
        return
    
    print(f"\nDataset loaded:")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Number of classes: {len(class_names)}")
    print(f"Feature vector size: {X_train.shape[1]}")
    
    # Combine train and validation for better training
    X_train_full = np.vstack([X_train, X_val])
    y_train_full = np.hstack([y_train, y_val])
    
    # Feature scaling
    print("\n4. Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_full)
    X_test_scaled = scaler.transform(X_test)
    
    # Train SVM with different kernels
    kernels = ['linear', 'rbf', 'poly']
    results = {}
    
    for kernel in kernels:
        print(f"\n5. Training SVM with {kernel} kernel...")
        
        # Create and train SVM
        svm = SVC(kernel=kernel, random_state=42, probability=True)
        svm.fit(X_train_scaled, y_train_full)
        
        # Predictions
        y_pred = svm.predict(X_test_scaled)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Accuracy with {kernel} kernel: {accuracy:.4f}")
        
        results[kernel] = {
            'model': svm,
            'accuracy': accuracy,
            'predictions': y_pred
        }
    
    # Find best kernel
    best_kernel = max(results.keys(), key=lambda k: results[k]['accuracy'])
    best_model = results[best_kernel]['model']
    best_accuracy = results[best_kernel]['accuracy']
    best_predictions = results[best_kernel]['predictions']
    
    print(f"\n" + "=" * 60)
    print(f"BEST MODEL: SVM with {best_kernel} kernel")
    print(f"BEST ACCURACY: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
    print("=" * 60)
    
    # Detailed classification report
    print("\n6. Detailed Classification Report:")
    print(classification_report(y_test, best_predictions, 
                               target_names=class_names))
    
    # Confusion Matrix
    print("\n7. Generating Confusion Matrix...")
    cm = confusion_matrix(y_test, best_predictions)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - SVM ({best_kernel} kernel)\nAccuracy: {best_accuracy:.4f}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig('svm_confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Feature importance analysis (for linear kernel)
    if best_kernel == 'linear':
        print("\n8. Feature Importance Analysis (Linear SVM)...")
        
        # Get feature weights
        feature_weights = best_model.coef_
        
        # Calculate average importance across classes
        avg_importance = np.mean(np.abs(feature_weights), axis=0)
        
        # Plot top features
        top_features = np.argsort(avg_importance)[-20:]
        
        plt.figure(figsize=(12, 6))
        plt.barh(range(len(top_features)), avg_importance[top_features])
        plt.yticks(range(len(top_features)), [f'Feature_{i}' for i in top_features])
        plt.xlabel('Average Absolute Weight')
        plt.title('Top 20 Most Important Features (Linear SVM)')
        plt.tight_layout()
        plt.savefig('svm_feature_importance.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    # Comparison with other kernels
    print("\n9. Kernel Comparison:")
    print("-" * 40)
    for kernel, result in results.items():
        print(f"{kernel:10} kernel: {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)")
    
    print(f"\n" + "=" * 60)
    print("SVM TRAINING COMPLETED!")
    print(f"Best performing kernel: {best_kernel}")
    print(f"Best accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
    print("=" * 60)
    
    return best_model, scaler, class_names, best_accuracy

if __name__ == "__main__":
    model, scaler, classes, accuracy = train_svm_classifier()
