# Breast Cancer Classification using Neural Networks

A machine learning project that uses a neural network to classify breast cancer tumors as malignant or benign using the Wisconsin Breast Cancer Dataset.

## 🎯 Project Overview

This project implements a deep learning solution for breast cancer diagnosis using a neural network built with TensorFlow/Keras. The model achieves **96.49% accuracy** with an **AUC score of 0.9957**, demonstrating excellent performance for medical diagnosis classification.

## 📊 Dataset

- **Source**: Wisconsin Breast Cancer Dataset from scikit-learn
- **Features**: 30 numerical features computed from digitized images of breast mass
- **Samples**: 569 instances
- **Classes**: 
  - 0: Malignant (212 cases)
  - 1: Benign (357 cases)
- **Split**: 80% training, 20% testing with validation split of 10%

## 🏗️ Model Architecture

```
Neural Network Architecture:
├── Input Layer: 30 features
├── Hidden Layer 1: 20 neurons (ReLU activation)
├── Hidden Layer 2: 10 neurons (ReLU activation)
├── Hidden Layer 3: 5 neurons (ReLU activation)
└── Output Layer: 1 neuron (Sigmoid activation)

Total Parameters: 801
Optimizer: Adam
Loss Function: Binary Crossentropy
```

## 🚀 Results

### Model Performance
- **Test Accuracy**: 96.49%
- **AUC Score**: 0.9957
- **Precision**: 95% (Malignant), 97% (Benign)
- **Recall**: 95% (Malignant), 97% (Benign)
- **F1-Score**: 95% (Malignant), 97% (Benign)

### Confusion Matrix
```
                Predicted
Actual     Malignant  Benign
Malignant      41      2
Benign          2     69
```

Only 4 misclassifications out of 114 test samples!

## 📁 Project Structure

```
proj2/
├── proj2.ipynb                    # Main Jupyter notebook with complete analysis
├── breast_cancer_model.h5         # Trained model (HDF5 format)
├── breast_cancer_model.keras      # Trained model (Native Keras format - recommended)
├── breast_cancer_savedmodel/      # Model exported for TensorFlow Serving/TFLite
├── model_summary.txt              # Model architecture summary
└── README.md                      # This file
```

## 🛠️ Installation & Requirements

### Prerequisites
```bash
Python 3.8+
Jupyter Notebook
```

### Required Libraries
```bash
pip install numpy pandas matplotlib scikit-learn tensorflow seaborn
```

### Alternative (using conda)
```bash
conda install numpy pandas matplotlib scikit-learn tensorflow seaborn
```

## 🔧 Usage

### 1. Running the Complete Analysis
```bash
# Clone or download the project
cd proj2

# Start Jupyter Notebook
jupyter notebook proj2.ipynb

# Run all cells sequentially
```

### 2. Loading and Using the Trained Model
```python
import tensorflow as tf
import numpy as np
from sklearn.preprocessing import StandardScaler

# Load the trained model
model = tf.keras.models.load_model('breast_cancer_model.keras')

# Prepare your data (must be scaled the same way as training data)
# scaler = StandardScaler()
# your_data_scaled = scaler.fit_transform(your_data)

# Make predictions
predictions = model.predict(your_data_scaled)
binary_predictions = (predictions > 0.5).astype(int)

print("Predictions:", binary_predictions.flatten())
print("Probabilities:", predictions.flatten())
```

### 3. Model Evaluation on New Data
```python
from sklearn.metrics import accuracy_score, classification_report

# Evaluate model performance
accuracy = accuracy_score(y_true, binary_predictions)
print(f"Accuracy: {accuracy:.4f}")
print(classification_report(y_true, binary_predictions))
```

## 📈 Key Features

- **Data Preprocessing**: StandardScaler normalization for optimal neural network performance
- **Model Visualization**: Training/validation curves, confusion matrix, ROC curve
- **Comprehensive Evaluation**: Multiple metrics including precision, recall, F1-score, and AUC
- **Model Persistence**: Multiple save formats for different use cases
- **Reproducibility**: Fixed random seeds for consistent results

## 🔍 Methodology

1. **Data Loading**: Load Wisconsin Breast Cancer Dataset from scikit-learn
2. **Data Preprocessing**: 
   - Feature-target separation
   - Train-test split (80-20)
   - StandardScaler normalization
3. **Model Building**: Sequential neural network with dropout-like architecture
4. **Training**: 20 epochs with validation monitoring
5. **Evaluation**: Comprehensive metrics and visualizations
6. **Model Saving**: Multiple formats for deployment flexibility

## 📊 Visualizations

The notebook includes several key visualizations:
- Training and validation accuracy/loss curves
- Confusion matrix heatmap
- ROC curve with AUC score
- Sample predictions comparison

## 🎯 Business Impact

This model can be used as a supportive tool for medical professionals in:
- **Early Detection**: High accuracy in identifying malignant tumors
- **Reduced False Positives**: 97% precision for benign classification
- **Clinical Decision Support**: Probability scores for risk assessment
- **Screening Efficiency**: Automated preliminary analysis

## ⚠️ Important Notes

- This model is for **educational and research purposes only**
- **Not intended for actual medical diagnosis**
- Always consult qualified medical professionals for health-related decisions
- Model performance may vary with different datasets or populations

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Create a Pull Request

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- Wisconsin Breast Cancer Dataset from UCI Machine Learning Repository
- Scikit-learn for dataset access and preprocessing tools
- TensorFlow/Keras for deep learning framework
- The open-source community for excellent documentation and resources

---

**Note**: This project demonstrates the application of neural networks in medical data analysis. The high accuracy achieved (96.49%) showcases the potential of machine learning in healthcare applications.
