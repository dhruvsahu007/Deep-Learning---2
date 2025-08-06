"""
Q2: Single-Layer Custom ANN Implementation
Author: Deep Learning Assignment
Date: August 6, 2025

This script implements a single-layer artificial neural network using basic PyTorch operations:
- Binary classification dataset generation
- Manual forward pass implementation
- Binary cross-entropy loss calculation
- Manual gradient computation and weight updates
- Training loop with loss tracking
"""

import torch
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

class SingleLayerANN:
    def __init__(self, input_size):
        """
        Initialize single layer ANN with random weights and zero bias
        
        Args:
            input_size (int): Number of input features
        """
        # Initialize weights and bias with requires_grad=True for automatic differentiation
        self.W = torch.randn(input_size, 1, requires_grad=True, dtype=torch.float32)
        self.b = torch.zeros(1, 1, requires_grad=True, dtype=torch.float32)
        
        print(f"Initialized weights shape: {self.W.shape}")
        print(f"Initialized bias shape: {self.b.shape}")
        print(f"Initial weights: {self.W.T}")
        print(f"Initial bias: {self.b.item()}")
    
    def forward(self, X):
        """
        Forward pass: Y = sigmoid(W^T * X + b)
        
        Args:
            X (torch.Tensor): Input features
            
        Returns:
            torch.Tensor: Predicted probabilities
        """
        # Linear transformation: Z = X @ W + b
        Z = X @ self.W + self.b
        
        # Apply sigmoid activation
        Y_pred = torch.sigmoid(Z)
        
        return Y_pred
    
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
        Perform one training step
        
        Args:
            X (torch.Tensor): Input features
            Y (torch.Tensor): True labels
            learning_rate (float): Learning rate for weight updates
            
        Returns:
            float: Loss value
        """
        # Forward pass
        Y_pred = self.forward(X)
        
        # Compute loss
        loss = self.compute_loss(Y_pred, Y)
        
        # Backward pass - compute gradients
        loss.backward()
        
        # Manual weight update using gradients
        with torch.no_grad():
            self.W -= learning_rate * self.W.grad
            self.b -= learning_rate * self.b.grad
            
            # Zero gradients for next iteration
            self.W.grad.zero_()
            self.b.grad.zero_()
        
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
            Y_pred = self.forward(X)
            return (Y_pred > 0.5).float()
    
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

def generate_dataset():
    """
    Generate binary classification dataset and save to CSV
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test) as torch tensors
    """
    print("Generating binary classification dataset...")
    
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
    
    # Create DataFrame and save to CSV
    df = pd.DataFrame(X, columns=['f1', 'f2'])
    df['label'] = y
    df.to_csv('D:/Desktop/Masai/Deep Learning - 2/binary_data.csv', index=False)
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
    
    return X_train, X_test, y_train, y_test

def train_model(model, X_train, y_train, X_test, y_test, epochs=100, learning_rate=0.01):
    """
    Train the single layer ANN
    
    Args:
        model: SingleLayerANN instance
        X_train, y_train: Training data
        X_test, y_test: Test data
        epochs: Number of training epochs
        learning_rate: Learning rate
    """
    print(f"\nTraining Single Layer ANN for {epochs} epochs...")
    print(f"Learning rate: {learning_rate}")
    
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot loss
    ax1.plot(train_losses)
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Binary Cross Entropy Loss')
    ax1.grid(True)
    
    # Plot accuracy
    epochs_acc = list(range(10, len(train_losses) + 1, 10))
    ax2.plot(epochs_acc, train_accuracies, label='Train Accuracy', marker='o')
    ax2.plot(epochs_acc, test_accuracies, label='Test Accuracy', marker='s')
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('D:/Desktop/Masai/Deep Learning - 2/Q2_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    print("=" * 70)
    print("Q2: Single-Layer Custom ANN Implementation")
    print("=" * 70)
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Generate dataset
    X_train, X_test, y_train, y_test = generate_dataset()
    
    # Initialize model
    input_size = X_train.shape[1]
    model = SingleLayerANN(input_size)
    
    # Train model
    train_losses, train_accuracies, test_accuracies = train_model(
        model, X_train, y_train, X_test, y_test, 
        epochs=100, learning_rate=0.1
    )
    
    # Final evaluation
    print("\n" + "=" * 50)
    print("FINAL RESULTS:")
    print("=" * 50)
    final_train_acc = model.accuracy(X_train, y_train)
    final_test_acc = model.accuracy(X_test, y_test)
    final_loss = train_losses[-1]
    
    print(f"Final Training Loss: {final_loss:.4f}")
    print(f"Final Training Accuracy: {final_train_acc:.2f}%")
    print(f"Final Test Accuracy: {final_test_acc:.2f}%")
    
    # Display final weights and bias
    print(f"\nFinal weights: {model.W.T.detach().numpy()}")
    print(f"Final bias: {model.b.item():.4f}")
    
    # Plot results
    plot_results(train_losses, train_accuracies, test_accuracies)
    
    print("\n" + "=" * 70)
    print("Q2 Completed Successfully!")
    print("=" * 70)

if __name__ == "__main__":
    main()
