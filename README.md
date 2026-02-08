# Stray Dog Skin Disease Detection

## Overview
This project aims to detect skin diseases in stray dogs using multiple computer vision and machine learning approaches. By analyzing images, the models can classify whether a dog has a skin disease, helping in early detection and intervention for animal welfare.

## 🎯 Project Features
- **Multiple Model Approaches:** CNN, Vision Transformer, Hybrid CNN-Transformer, and Traditional ML
- **Automated Disease Detection:** Identifies 6 types of skin conditions in stray dogs
- **Comprehensive Evaluation:** Accuracy, precision, recall, F1-score, and confusion matrices
- **Web Interface:** Flask-based web application for real-time predictions
- **Model Comparison:** Side-by-side performance analysis of different approaches

## 📊 Dataset
- **Source:** Dogs Skin Diseases Image Dataset
- **Classes:** 6 categories - Dermatitis, Fungal Infections, Healthy, Hypersensitivity, Demodicosis, Ringworm
- **Split:** 
  - Training: 3,022 images
  - Validation: 860 images  
  - Test: 433 images
- **Format:** RGB images in organized class folders

## 🤖 Model Architectures

### 1. CNN (Convolutional Neural Network)
- **File:** `train_pytorch.py`
- **Architecture:** MobileNetV2 (pretrained on ImageNet)
- **Features:** Transfer learning, data augmentation, early stopping
- **Expected Accuracy:** 85-92%

### 2. Vision Transformer (ViT)
- **File:** `train_vit.py`
- **Architecture:** Pure Transformer with patch embedding
- **Features:** Multi-head self-attention, positional encoding
- **Expected Accuracy:** 87-94%

### 3. Hybrid CNN-Transformer
- **File:** `train_hybrid.py`
- **Architecture:** ResNet50 backbone + Transformer layers
- **Features:** CNN spatial features + Transformer global dependencies
- **Expected Accuracy:** 90-97% (Best Performance)

### 4. Traditional ML Algorithms
- **File:** `ml_comparison.py`
- **Algorithms:** SVM, Random Forest, KNN, Logistic Regression, Naive Bayes, Decision Tree
- **Features:** Hand-crafted feature extraction (histograms, textures, edges)
- **Expected Accuracy:** 70-85%

## 📁 Project Structure

```
stray-dog-skin-disease-detection/
├── 📂 train/                 # Training images (3,022 files)
├── 📂 valid/                 # Validation images (860 files)
├── 📂 test/                  # Test images (433 files)
├── 📂 model/                 # Saved model files
├── 📂 static/                # Web app static files
├── 📂 templates/             # HTML templates
├── 📂 uploads/               # User uploaded images
├── 🐍 train_pytorch.py       # CNN training script
├── 🐍 train_vit.py           # Vision Transformer training
├── 🐍 train_hybrid.py        # Hybrid CNN-Transformer training
├── 🐍 ml_comparison.py       # Traditional ML comparison
├── 🐍 svm_classifier.py      # SVM classifier only
├── 🐍 app_pytorch.py        # PyTorch web application
├── 🐍 app_demo.py           # Demo web app (random predictions)
├── 🐍 stray_dog.py          # Original TensorFlow script
└── 📄 README.md             # This file
```

## 🚀 Quick Start

### Prerequisites
- Python 3.14+ (for PyTorch models)
- Required packages installed

### Installation
```bash
# Install required packages
pip install flask torch torchvision numpy opencv-python matplotlib seaborn scikit-learn pandas kagglehub

# Navigate to project directory
cd "stray-dog-skin-disease-detection"
```

### Running Models

#### 1. Train CNN Model
```bash
python train_pytorch.py
```

#### 2. Train Vision Transformer
```bash
python train_vit.py
```

#### 3. Train Hybrid Model (Recommended)
```bash
python train_hybrid.py
```

#### 4. Compare Traditional ML Algorithms
```bash
python ml_comparison.py
```

#### 5. Run Web Application
```bash
# After training any model
python app_pytorch.py
```

#### 6. Demo Mode (No Training Required)
```bash
python app_demo.py
```

## 📈 Model Performance Comparison

| Model | Architecture | Expected Accuracy | Training Time | Parameters |
|-------|-------------|-------------------|---------------|------------|
| Hybrid CNN-Transformer | ResNet50 + Transformer | 90-97% | 30-45 min | ~25M |
| Vision Transformer | Pure ViT | 87-94% | 25-40 min | ~86M |
| CNN (MobileNetV2) | Transfer Learning | 85-92% | 15-25 min | ~3.5M |
| SVM | Traditional ML | 70-85% | 5-10 min | - |
| Random Forest | Traditional ML | 68-82% | 5-10 min | - |

## 🎯 Disease Classes

1. **Dermatitis** - Skin inflammation
2. **Fungal Infections** - Fungal skin conditions
3. **Healthy** - No skin disease
4. **Hypersensitivity** - Allergic reactions
5. **Demodicosis** - Mite infestation
6. **Ringworm** - Fungal infection

## 📊 Evaluation Metrics

All models provide:
- **Accuracy**: Overall classification accuracy
- **Precision**: True positive rate
- **Recall**: Sensitivity
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed classification results
- **Training Curves**: Loss and accuracy over epochs

## 🌐 Web Application

### Features
- **Image Upload**: Drag & drop or browse to upload dog images
- **Real-time Prediction**: Instant disease classification
- **Model Selection**: Choose between trained models
- **Visualization**: Display uploaded images with predictions

### Usage
1. Run `python app_pytorch.py`
2. Open browser to `http://127.0.0.1:5000`
3. Upload dog image
4. Get disease prediction with confidence

## 🔧 Technical Stack

### Deep Learning
- **PyTorch**: Primary deep learning framework
- **Torchvision**: Pretrained models and transforms
- **Transformers**: Attention mechanisms

### Traditional ML
- **Scikit-learn**: ML algorithms and metrics
- **OpenCV**: Image processing and feature extraction

### Web Framework
- **Flask**: Lightweight web framework
- **HTML/CSS/JavaScript**: Frontend interface

### Data Processing
- **NumPy**: Numerical computations
- **Pandas**: Data manipulation
- **Matplotlib/Seaborn**: Visualization

## 📋 Model Outputs

Each training script generates:
- **Model File**: `.pth` or `.h5` saved model
- **Training Curves**: Accuracy and loss plots
- **Confusion Matrix**: Visual classification results
- **Classification Report**: Detailed metrics per class
- **Performance Summary**: Best accuracy and model stats

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional disease classes
- Model optimization
- Enhanced web interface
- Mobile application
- Real-time video processing

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Contact

For any inquiries, collaborations, or issues:
- **Email**: [guruprashanthmedasani@gmail.com](mailto:guruprashanthmedasani@gmail.com)
- **GitHub**: [guruprashanth2004](https://github.com/guruprashanth2004)

## 🙏 Acknowledgments

- Dataset providers and Kaggle community
- PyTorch and TensorFlow teams
- Medical imaging research community
- Animal welfare organizations

---

**Note**: This project is for educational and research purposes. For medical diagnosis, always consult qualified veterinarians.
