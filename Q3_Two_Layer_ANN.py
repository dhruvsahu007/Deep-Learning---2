"""
Q3: Two-Layer Custom ANN Implementation (2-4-1 Architecture)
Author: Deep Learning Assignment
Date: August 6, 2025

This script implements a two-layer artificial neural network using basic PyTorch operations:
- Input layer: 2 features
- Hidden layer: 4 neurons with ReLU activation
- Output layer: 1 neuron with Sigmoid activation
- Manual forward and backward pass implementation
- Binary cross-entropy loss calculation
- Manual gradient computation and weight updates
"""

import torch
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

class TwoLayerANN:
    def __init__(self, input_size, hidden_size, output_size):
        """
        Initialize two-layer ANN with random weights and zero biases
        
        Args:
            input_size (int): Number of input features (2)
            hidden_size (int): Number of hidden neurons (4)
            output_size (int): Number of output neurons (1)
        """
        # Initialize weights and biases for layer 1 (input to hidden)
        self.W1 = torch.randn(input_size, hidden_size, requires_grad=True, dtype=torch.float32)
        self.b1 = torch.zeros(1, hidden_size, requires_grad=True, dtype=torch.float32)
        
        # Initialize weights and biases for layer 2 (hidden to output)
        self.W2 = torch.randn(hidden_size, output_size, requires_grad=True, dtype=torch.float32)
        self.b2 = torch.zeros(1, output_size, requires_grad=True, dtype=torch.float32)
        
        print(f"Layer 1 - W1 shape: {self.W1.shape}, b1 shape: {self.b1.shape}")
        print(f"Layer 2 - W2 shape: {self.W2.shape}, b2 shape: {self.b2.shape}")
        print(f"Initial W1:\\n{self.W1}")
        print(f"Initial b1: {self.b1}")
        print(f"Initial W2:\\n{self.W2}")
        print(f"Initial b2: {self.b2}")
    
    def forward(self, X):
        """
        Forward pass through the two-layer network
        
        Architecture: X -> [Linear + ReLU] -> [Linear + Sigmoid] -> Y
        
        Args:
            X (torch.Tensor): Input features [batch_size, input_size]
            
        Returns:
            tuple: (Y_pred, Z1, A1, Z2) for potential debugging
        """
        # Layer 1: Linear transformation + ReLU activation
        Z1 = X @ self.W1 + self.b1  # Linear: Z1 = X * W1 + b1
        A1 = torch.relu(Z1)         # ReLU activation: A1 = ReLU(Z1)
        
        # Layer 2: Linear transformation + Sigmoid activation
        Z2 = A1 @ self.W2 + self.b2  # Linear: Z2 = A1 * W2 + b2
        Y_pred = torch.sigmoid(Z2)   # Sigmoid activation: Y = sigmoid(Z2)
        
        return Y_pred, Z1, A1, Z2
    
    def compute_loss(self, Y_pred, Y_true):
        """
        Compute Binary Cross Entropy Loss
        
        Args:
            Y_pred (torch.Tensor): Predicted probabilities
            Y_true (torch.Tensor): True labels
            
        Returns:
            torch.Tensor: BCE loss
        """
        # Add small epsilon to prevent log(0)
        epsilon = 1e-7
        Y_pred = torch.clamp(Y_pred, epsilon, 1 - epsilon)
        
        # Binary Cross Entropy: -[y*log(p) + (1-y)*log(1-p)]
        loss = -(Y_true * torch.log(Y_pred) + (1 - Y_true) * torch.log(1 - Y_pred))
        return torch.mean(loss)
    
    def train_step(self, X, Y, learning_rate):
        """
        Perform one training step with manual weight updates
        
        Args:
            X (torch.Tensor): Input features
            Y (torch.Tensor): True labels
            learning_rate (float): Learning rate for weight updates
            
        Returns:
            float: Loss value
        """
        # Forward pass
        Y_pred, Z1, A1, Z2 = self.forward(X)
        
        # Compute loss
        loss = self.compute_loss(Y_pred, Y)
        
        # Backward pass - compute gradients using autograd
        loss.backward()
        
        # Manual weight update using computed gradients
        with torch.no_grad():
            # Update weights and biases
            self.W1 -= learning_rate * self.W1.grad
            self.b1 -= learning_rate * self.b1.grad
            self.W2 -= learning_rate * self.W2.grad
            self.b2 -= learning_rate * self.b2.grad
            
            # Zero gradients for next iteration
            self.W1.grad.zero_()
            self.b1.grad.zero_()
            self.W2.grad.zero_()
            self.b2.grad.zero_()
        
        return loss.item()
    
    def predict(self, X):
        """
        Make predictions on new data
        
        Args:
            X (torch.Tensor): Input features
            
        Returns:
            torch.Tensor: Binary predictions (0 or 1)
        """
        with torch.no_grad():
            Y_pred, _, _, _ = self.forward(X)
            return (Y_pred > 0.5).float()
    
    def predict_proba(self, X):
        """
        Get prediction probabilities
        
        Args:
            X (torch.Tensor): Input features
            
        Returns:
            torch.Tensor: Prediction probabilities
        """
        with torch.no_grad():
            Y_pred, _, _, _ = self.forward(X)
            return Y_pred
    
    def accuracy(self, X, Y):
        """
        Calculate accuracy on given dataset
        
        Args:
            X (torch.Tensor): Input features
            Y (torch.Tensor): True labels
            
        Returns:
            float: Accuracy percentage
        """
        predictions = self.predict(X)
        correct = (predictions == Y).sum().item()
        total = Y.size(0)
        return (correct / total) * 100

def load_or_generate_dataset():
    """
    Load dataset from CSV or generate if not exists
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test) as torch tensors
    """
    csv_path = 'D:/Desktop/Masai/Deep Learning - 2/binary_data.csv'
    
    try:
        # Try to load existing dataset
        print("Loading dataset from binary_data.csv...")
        df = pd.read_csv(csv_path)
        X = df[['f1', 'f2']].values
        y = df['label'].values
        print("Dataset loaded successfully!")
        
    except FileNotFoundError:
        print("CSV not found. Generating new binary classification dataset...")
        
        # Generate dataset using sklearn
        X, y = make_classification(
            n_samples=1000,
            n_features=2,
            n_classes=2,
            n_redundant=0,
            n_informative=2,
            n_clusters_per_class=1,
            random_state=42
        )
        
        # Save to CSV
        df = pd.DataFrame(X, columns=['f1', 'f2'])
        df['label'] = y
        df.to_csv(csv_path, index=False)
        print("Dataset saved to binary_data.csv")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Convert to PyTorch tensors
    X_train = torch.FloatTensor(X_train)
    X_test = torch.FloatTensor(X_test)
    y_train = torch.FloatTensor(y_train).reshape(-1, 1)
    y_test = torch.FloatTensor(y_test).reshape(-1, 1)
    
    print(f"Training set shape: X={X_train.shape}, y={y_train.shape}")
    print(f"Test set shape: X={X_test.shape}, y={y_test.shape}")
    print(f"Class distribution - Train: {y_train.sum().item():.0f}/{len(y_train)}")
    print(f"Class distribution - Test: {y_test.sum().item():.0f}/{len(y_test)}")
    
    return X_train, X_test, y_train, y_test

def train_model(model, X_train, y_train, X_test, y_test, epochs=100, learning_rate=0.01):
    """
    Train the two-layer ANN
    
    Args:
        model: TwoLayerANN instance
        X_train, y_train: Training data
        X_test, y_test: Test data
        epochs: Number of training epochs
        learning_rate: Learning rate
    """
    print(f"\nTraining Two-Layer ANN (2-4-1) for {epochs} epochs...")
    print(f"Learning rate: {learning_rate}")
    print("Architecture: Input(2) -> Hidden(4, ReLU) -> Output(1, Sigmoid)")
    
    train_losses = []
    train_accuracies = []
    test_accuracies = []
    
    for epoch in range(epochs):
        # Training step
        loss = model.train_step(X_train, y_train, learning_rate)
        train_losses.append(loss)
        
        # Calculate accuracies every 10 epochs
        if (epoch + 1) % 10 == 0:
            train_acc = model.accuracy(X_train, y_train)
            test_acc = model.accuracy(X_test, y_test)
            train_accuracies.append(train_acc)
            test_accuracies.append(test_acc)
            
            print(f"Epoch {epoch + 1:3d}: Loss = {loss:.4f}, "
                  f"Train Acc = {train_acc:.2f}%, Test Acc = {test_acc:.2f}%")
    
    return train_losses, train_accuracies, test_accuracies

def plot_results(train_losses, train_accuracies, test_accuracies):
    """
    Plot training results
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot loss
    ax1.plot(train_losses, 'b-', linewidth=2)
    ax1.set_title('Training Loss (Two-Layer ANN)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Binary Cross Entropy Loss')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, len(train_losses))
    
    # Plot accuracy
    epochs_acc = list(range(10, len(train_losses) + 1, 10))
    ax2.plot(epochs_acc, train_accuracies, 'g-o', label='Train Accuracy', linewidth=2, markersize=6)
    ax2.plot(epochs_acc, test_accuracies, 'r-s', label='Test Accuracy', linewidth=2, markersize=6)
    ax2.set_title('Model Accuracy (Two-Layer ANN)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(10, len(train_losses))
    ax2.set_ylim(0, 100)
    
    plt.tight_layout()
    plt.savefig('D:/Desktop/Masai/Deep Learning - 2/Q3_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_model_weights(model):
    """
    Analyze and display model weights and biases
    """
    print("\n" + "=" * 60)
    print("MODEL WEIGHT ANALYSIS")
    print("=" * 60)
    
    with torch.no_grad():
        print("Layer 1 (Input -> Hidden):")
        print(f"W1 (weights):\\n{model.W1}")
        print(f"b1 (bias): {model.b1}")
        print(f"W1 mean: {model.W1.mean().item():.4f}, std: {model.W1.std().item():.4f}")
        
        print("\\nLayer 2 (Hidden -> Output):")
        print(f"W2 (weights):\\n{model.W2}")
        print(f"b2 (bias): {model.b2}")
        print(f"W2 mean: {model.W2.mean().item():.4f}, std: {model.W2.std().item():.4f}")

def test_forward_pass(model, X_test):
    """
    Test and display forward pass details for a few samples
    """
    print("\n" + "=" * 60)
    print("FORWARD PASS ANALYSIS (First 5 samples)")
    print("=" * 60)
    
    with torch.no_grad():
        sample_X = X_test[:5]
        Y_pred, Z1, A1, Z2 = model.forward(sample_X)
        
        for i in range(5):
            print(f"\\nSample {i+1}:")
            print(f"  Input: {sample_X[i].numpy()}")
            print(f"  Z1 (before ReLU): {Z1[i].numpy()}")
            print(f"  A1 (after ReLU): {A1[i].numpy()}")
            print(f"  Z2 (before Sigmoid): {Z2[i].numpy()}")
            print(f"  Output probability: {Y_pred[i].item():.4f}")
            print(f"  Predicted class: {(Y_pred[i] > 0.5).int().item()}")

def main():
    print("=" * 80)
    print("Q3: Two-Layer Custom ANN Implementation (2-4-1 Architecture)")
    print("=" * 80)
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Load or generate dataset
    X_train, X_test, y_train, y_test = load_or_generate_dataset()
    
    # Initialize model with 2-4-1 architecture
    input_size = 2    # 2 features
    hidden_size = 4   # 4 hidden neurons
    output_size = 1   # 1 output neuron
    
    print(f"\\nInitializing Two-Layer ANN with architecture: {input_size}-{hidden_size}-{output_size}")
    model = TwoLayerANN(input_size, hidden_size, output_size)
    
    # Train model
    train_losses, train_accuracies, test_accuracies = train_model(
        model, X_train, y_train, X_test, y_test, 
        epochs=150, learning_rate=0.1
    )
    
    # Final evaluation
    print("\\n" + "=" * 60)
    print("FINAL RESULTS:")
    print("=" * 60)
    final_train_acc = model.accuracy(X_train, y_train)
    final_test_acc = model.accuracy(X_test, y_test)
    final_loss = train_losses[-1]
    
    print(f"Final Training Loss: {final_loss:.4f}")
    print(f"Final Training Accuracy: {final_train_acc:.2f}%")
    print(f"Final Test Accuracy: {final_test_acc:.2f}%")
    
    # Analyze model weights
    analyze_model_weights(model)
    
    # Test forward pass
    test_forward_pass(model, X_test)
    
    # Plot results
    plot_results(train_losses, train_accuracies, test_accuracies)
    
    print("\\n" + "=" * 80)
    print("Q3 Completed Successfully!")
    print("Architecture Summary:")
    print("- Input Layer: 2 features")
    print("- Hidden Layer: 4 neurons with ReLU activation")
    print("- Output Layer: 1 neuron with Sigmoid activation")
    print("- Loss Function: Binary Cross Entropy")
    print("- Optimizer: Manual gradient descent")
    print("=" * 80)

if __name__ == "__main__":
    main()
