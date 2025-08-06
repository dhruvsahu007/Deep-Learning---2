"""
Q1: PyTorch Fundamentals - Tensor Creation and Operations
Author: Deep Learning Assignment
Date: August 6, 2025

This script demonstrates basic PyTorch tensor operations including:
- Tensor creation
- Matrix multiplication
- Element-wise operations
- GPU/CPU device handling
"""

import torch
import numpy as np

def main():
    print("=" * 60)
    print("Q1: PyTorch Tensor Creation and Operations")
    print("=" * 60)
    
    # Check device availability
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Available device: {device}")
    print()
    
    # Create tensors A and B
    print("Step 1: Creating tensors A and B")
    A = torch.randn(3, 2)
    B = torch.randn(2, 3)
    
    print(f"A: {A}")
    print(f"A shape: {A.shape}")
    print()
    print(f"B: {B}")
    print(f"B shape: {B.shape}")
    print()
    
    # Matrix multiplication: C = A @ B
    print("Step 2: Matrix multiplication C = A @ B")
    C = A @ B
    print(f"C: {C}")
    print(f"C shape: {C.shape}")
    print()
    
    # Element-wise addition: D = A + torch.ones_like(A)
    print("Step 3: Element-wise addition D = A + ones_like(A)")
    D = A + torch.ones_like(A)
    print(f"D: {D}")
    print(f"D shape: {D.shape}")
    print()
    
    # Move tensors to GPU if available
    print("Step 4: Moving tensors to device")
    A_device = A.to(device)
    B_device = B.to(device)
    C_device = C.to(device)
    D_device = D.to(device)
    
    print(f"A is on device: {A_device.device}")
    print(f"B is on device: {B_device.device}")
    print(f"C is on device: {C_device.device}")
    print(f"D is on device: {D_device.device}")
    print()
    
    # Additional tensor operations for demonstration
    print("Step 5: Additional tensor operations")
    
    # Tensor properties
    print(f"A data type: {A.dtype}")
    print(f"A requires gradient: {A.requires_grad}")
    print()
    
    # Element-wise operations
    E = A * 2  # Scalar multiplication
    F = torch.square(A)  # Element-wise square
    G = torch.sum(A, dim=0)  # Sum along dimension 0
    H = torch.mean(A, dim=1)  # Mean along dimension 1
    
    print(f"E (A * 2): {E}")
    print(f"F (A^2): {F}")
    print(f"G (sum along dim 0): {G}")
    print(f"H (mean along dim 1): {H}")
    print()
    
    # Tensor reshaping
    print("Step 6: Tensor reshaping operations")
    A_reshaped = A.view(-1)  # Flatten
    A_transposed = A.T  # Transpose
    
    print(f"A flattened: {A_reshaped}")
    print(f"A transposed: {A_transposed}")
    print(f"A transposed shape: {A_transposed.shape}")
    print()
    
    print("=" * 60)
    print("Q1 Completed Successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()
