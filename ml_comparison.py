import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
from PIL import Image
import cv2
from tqdm import tqdm
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')

# Dataset paths
train_dir = "train"
valid_dir = "valid"
test_dir = "test"

def extract_features(image_path, size=(64, 64)):
    """Extract features from image using multiple methods"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        img = cv2.resize(img, size)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        features = []
        
        # RGB Histograms
        for i in range(3):
            hist = cv2.calcHist([img], [i], None, [32], [0, 256])
            features.extend(hist.flatten())
        
        # HSV Histograms
        for i in range(3):
            hist = cv2.calcHist([hsv], [i], None, [16], [0, 256])
            features.extend(hist.flatten())
        
        # Gray histogram
        hist_gray = cv2.calcHist([gray], [0], None, [32], [0, 256])
        features.extend(hist_gray.flatten())
        
        # Texture features
        features.append(np.std(gray))
        features.append(np.mean(gray))
        
        # Edge features
        edges = cv2.Canny(gray, 50, 150)
        features.append(np.sum(edges > 0) / (size[0] * size[1]))
        
        # Statistical features
        features.append(np.var(gray))
        features.append(np.max(gray))
        features.append(np.min(gray))
        
        return np.array(features, dtype=np.float32)
    
    except Exception as e:
        return None

def load_dataset(data_dir):
    """Load dataset and extract features"""
    X = []
    y = []
    class_names = []
    
    if not os.path.exists(data_dir):
        return X, y, class_names
    
    class_names = sorted([d for d in os.listdir(data_dir) 
                          if os.path.isdir(os.path.join(data_dir, d))])
    
    for class_idx, class_name in enumerate(class_names):
        class_path = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_path):
            continue
            
        image_files = [f for f in os.listdir(class_path) 
                       if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        for img_file in image_files:
            img_path = os.path.join(class_path, img_file)
            features = extract_features(img_path)
            
            if features is not None:
                X.append(features)
                y.append(class_idx)
    
    return np.array(X), np.array(y), class_names

def compare_ml_algorithms():
    """Compare multiple ML algorithms"""
    
    print("=" * 70)
    print("ML ALGORITHMS COMPARISON FOR DOG SKIN DISEASE DETECTION")
    print("=" * 70)
    
    # Load datasets
    print("\nLoading datasets...")
    X_train, y_train, class_names = load_dataset(train_dir)
    X_val, y_val, _ = load_dataset(valid_dir)
    X_test, y_test, _ = load_dataset(test_dir)
    
    if len(X_train) == 0 or len(X_test) == 0:
        print("No data found! Please check dataset directories.")
        return
    
    # Combine train and validation
    X_train_full = np.vstack([X_train, X_val])
    y_train_full = np.hstack([y_train, y_val])
    
    print(f"Dataset: {len(X_train_full)} training, {len(X_test)} test samples")
    print(f"Classes: {class_names}")
    print(f"Features: {X_train_full.shape[1]}")
    
    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_full)
    X_test_scaled = scaler.transform(X_test)
    
    # Define models
    models = {
        'SVM (RBF)': SVC(kernel='rbf', random_state=42),
        'SVM (Linear)': SVC(kernel='linear', random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Naive Bayes': GaussianNB(),
        'Decision Tree': DecisionTreeClassifier(random_state=42)
    }
    
    results = {}
    
    print("\nTraining and evaluating models...")
    print("-" * 70)
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Train model
        model.fit(X_train_scaled, y_train_full)
        
        # Predictions
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'predictions': y_pred
        }
        
        print(f"{name:20} Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Sort results by accuracy
    sorted_results = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    
    print("\n" + "=" * 70)
    print("RANKING OF ALGORITHMS")
    print("=" * 70)
    
    for i, (name, result) in enumerate(sorted_results, 1):
        print(f"{i}. {name:20} - {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)")
    
    # Best model details
    best_name, best_result = sorted_results[0]
    
    print(f"\n" + "=" * 70)
    print(f"BEST MODEL: {best_name}")
    print(f"BEST ACCURACY: {best_result['accuracy']:.4f} ({best_result['accuracy']*100:.2f}%)")
    print("=" * 70)
    
    # Detailed report for best model
    print(f"\nDetailed Classification Report for {best_name}:")
    print(classification_report(y_test, best_result['predictions'], 
                               target_names=class_names))
    
    # Confusion matrix for best model
    cm = confusion_matrix(y_test, best_result['predictions'])
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - {best_name}\nAccuracy: {best_result["accuracy"]:.4f}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig('best_model_confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Comparison chart
    names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in names]
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(names, accuracies, color='skyblue', alpha=0.7)
    plt.xlabel('Machine Learning Algorithms')
    plt.ylabel('Accuracy')
    plt.title('ML Algorithm Comparison for Dog Skin Disease Detection')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('ml_algorithm_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return results, class_names

if __name__ == "__main__":
    results, classes = compare_ml_algorithms()
