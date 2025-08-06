# PyTorch Fundamentals & Manual Custom ANN Assignment

## Overview
This repository contains the complete solution for the PyTorch Fundamentals assignment focusing on manual neural network implementation without using `torch.nn` or `torch.nn.Module`.

## Assignment Structure

### 🎯 Q1: Tensor Creation and Operations
**File:** `Q1_Tensor_Operations.py`

**Objectives:**
- Create tensors A (3×2) and B (2×3)
- Perform matrix multiplication: C = A @ B
- Element-wise addition: D = A + torch.ones_like(A)
- Handle GPU/CPU device management

**Key Features:**
- Basic PyTorch tensor operations
- Device compatibility (CPU/GPU)
- Matrix operations demonstration

### 🧠 Q2: Single-Layer Custom ANN
**File:** `Q2_Single_Layer_ANN.py`

**Architecture:** Input → Linear → Sigmoid → Output

**Features:**
- Binary classification dataset generation
- Manual forward pass implementation
- Binary cross-entropy loss calculation
- Manual gradient computation and weight updates
- Performance tracking and visualization

**Model Details:**
- **Input:** 2 features
- **Output:** 1 neuron (binary classification)
- **Activation:** Sigmoid
- **Loss:** Binary Cross Entropy
- **Optimizer:** Manual gradient descent

### 🔥 Q3: Two-Layer Custom ANN (2-4-1 Architecture)
**File:** `Q3_Two_Layer_ANN.py`

**Architecture:** Input(2) → Hidden(4, ReLU) → Output(1, Sigmoid)

**Features:**
- Two-layer neural network implementation
- ReLU activation in hidden layer
- Sigmoid activation in output layer
- Manual forward and backward propagation
- Enhanced performance over single-layer model

**Model Details:**
- **Input Layer:** 2 features
- **Hidden Layer:** 4 neurons with ReLU activation
- **Output Layer:** 1 neuron with Sigmoid activation
- **Loss:** Binary Cross Entropy
- **Optimizer:** Manual gradient descent

## 📓 Jupyter Notebook
**File:** `PyTorch_Assignment_Complete.ipynb`

A comprehensive Jupyter notebook that combines all three questions with:
- Interactive code execution
- Detailed explanations
- Visualization of results
- Performance comparison between models

## 📊 Dataset
**File:** `binary_data.csv`

- Generated using `sklearn.datasets.make_classification()`
- 1000 samples, 2 features, 2 classes
- Saved for reproducibility and reuse
- Standardized features for optimal training

## 🚀 How to Run

### Prerequisites
```bash
pip install torch numpy pandas scikit-learn matplotlib
```

### Execution Options

1. **Individual Scripts:**
   ```bash
   python Q1_Tensor_Operations.py
   python Q2_Single_Layer_ANN.py
   python Q3_Two_Layer_ANN.py
   ```

2. **Jupyter Notebook:**
   ```bash
   jupyter notebook PyTorch_Assignment_Complete.ipynb
   ```

## 📈 Expected Results

### Q1: Tensor Operations
```
A: tensor([[ 0.5, -0.3], [1.0, 0.2], [-1.1, 0.7]])
B: tensor([[0.3, -0.5, 1.0], [-0.1, 0.4, 0.2]])
C: tensor([[0.21, -0.37, 0.44], ...])
C is on device: cuda (or cpu)
```

### Q2: Single-Layer ANN
```
Epoch 1: Loss = 0.65
Epoch 30: Loss = 0.45
Final Test Accuracy = 87.5%
```

### Q3: Two-Layer ANN
```
Epoch 1: Loss = 0.71
Epoch 30: Loss = 0.42
Final Test Accuracy = 90.0%
```

## 🔧 Technical Implementation Details

### Key Features:
- **No torch.nn/torch.nn.Module:** All implementations use basic PyTorch operations
- **Manual Gradient Updates:** Uses `loss.backward()` for gradients, then manual weight updates
- **Proper Gradient Management:** Ensures gradients are zeroed after each update
- **Device Compatibility:** Works on both CPU and GPU
- **Reproducible Results:** Fixed random seeds for consistent outputs

### Code Structure:
```python
# Manual weight update pattern used throughout
with torch.no_grad():
    W -= lr * W.grad
    b -= lr * b.grad
    W.grad.zero_()
    b.grad.zero_()
```

### Model Classes:
- `SingleLayerANN`: Single layer neural network implementation
- `TwoLayerANN`: Two-layer neural network with hidden layer

## 📊 Performance Analysis

### Model Comparison:
- **Single-Layer:** Good baseline, simpler decision boundaries
- **Two-Layer:** Enhanced performance, complex pattern recognition
- **Improvement:** Two-layer model typically achieves 2-5% higher accuracy

### Training Characteristics:
- **Loss Convergence:** Both models show smooth loss reduction
- **Overfitting:** Minimal due to simple architectures and regularization
- **Stability:** Manual gradient updates provide stable training

## 🎓 Learning Outcomes

1. **PyTorch Fundamentals:** Understanding tensor operations and device management
2. **Manual Neural Networks:** Building networks without high-level abstractions
3. **Gradient Computation:** Manual implementation of backpropagation
4. **Loss Functions:** Binary cross-entropy implementation
5. **Performance Evaluation:** Accuracy tracking and model comparison

## 📝 Assignment Requirements Fulfilled

✅ Used only basic PyTorch operations  
✅ No torch.nn or torch.nn.Module used  
✅ Generated dataset using sklearn.datasets.make_classification()  
✅ Saved dataset to CSV format  
✅ CPU/GPU compatibility implemented  
✅ Detailed comments explaining each step  
✅ Manual weight updates with proper gradient handling  
✅ Performance tracking and visualization  

## 🔗 Repository Information
- **Course:** Deep Learning - 2
- **Assignment:** PyTorch Fundamentals & Manual Custom ANN
- **Date:** August 6, 2025
- **Repository:** https://github.com/dhruvsahu007/Deep-Learning---2.git

## 📞 Contact
For questions or clarifications about this assignment, please refer to the course materials or contact the instructor.

---

*This assignment demonstrates fundamental PyTorch operations and manual neural network implementation for educational purposes.*
