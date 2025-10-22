# -*- coding: utf-8 -*-
"""
Created on Wed Oct 22 16:52:35 2025

@author: taske
"""

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

# Generate dataset (same as guided example)
def create_shapes_dataset(n_samples=1000):
    data = []
    for _ in range(n_samples):
        img = torch.zeros(28, 28)
        if np.random.rand() > 0.5:
            center = (14, 14)
            radius = np.random.randint(6, 10)
            y, x = torch.meshgrid(torch.arange(28), torch.arange(28), indexing='ij')
            mask = (x - center[0])**2 + (y - center[1])**2 <= radius**2
            img[mask] = 1.0
        else:
            size = np.random.randint(10, 18)
            start = (14 - size//2, 14 - size//2)
            img[start[0]:start[0]+size, start[1]:start[1]+size] = 1.0
        data.append(img)
    return torch.stack(data).unsqueeze(1)

# TODO 1: Build the Generator
# Hint: Takes noise vector as input, outputs 28x28 image
# Think about: How many layers? What activations? Final activation should output values in [0,1]
class Generator(nn.Module):
    def __init__(self, noise_dim=100):
        super().__init__()
        # TODO: Define your network architecture
        # Remember: noise_dim -> hidden layers -> 28*28 output
        pass
    
    def forward(self, z):
        # TODO: Implement forward pass
        # Don't forget to reshape output to (batch, 1, 28, 28)
        pass

# TODO 2: Build the Discriminator  
# Hint: Takes image as input, outputs single value [0,1] (fake vs real)
# Think about: Should you use ReLU or LeakyReLU? Why?
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: Define your network architecture
        # Remember: 28*28 input -> hidden layers -> 1 output
        pass
    
    def forward(self, x):
        # TODO: Implement forward pass
        # Hint: Flatten the image first
        pass

# Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
noise_dim = 100
batch_size = 64
epochs = 50

# Create data
real_data = create_shapes_dataset(1000)
dataloader = DataLoader(TensorDataset(real_data), batch_size=batch_size, shuffle=True)

# TODO 3: Initialize your networks
# Hint: Create instances of Generator and Discriminator, move to device
G = None  # TODO
D = None  # TODO

# TODO 4: Create optimizers
# Hint: You need TWO separate optimizers, one for G and one for D
# Try lr=0.0002 and betas=(0.5, 0.999) for Adam
opt_G = None  # TODO
opt_D = None  # TODO

# Loss function
criterion = nn.BCELoss()

# Track losses
g_losses, d_losses = [], []

print("Starting GAN Training...")

for epoch in range(epochs):
    g_loss_epoch, d_loss_epoch = 0, 0
    
    for real_imgs, in dataloader:
        real_imgs = real_imgs.to(device)
        batch_size_current = real_imgs.size(0)
        
        # TODO 5: Create labels for real and fake images
        # Hint: Real labels should be 1s, fake labels should be 0s
        # Shape should be (batch_size_current, 1)
        real_labels = None  # TODO
        fake_labels = None  # TODO
        
        # TODO 6: Train Discriminator
        # Step 1: Zero gradients
        # TODO
        
        # Step 2: Get discriminator's prediction on real images
        real_output = None  # TODO: Pass real_imgs through D
        d_loss_real = None  # TODO: Calculate loss using criterion
        
        # Step 3: Generate fake images
        z = None  # TODO: Sample random noise (batch_size_current, noise_dim)
        fake_imgs = None  # TODO: Pass z through G
        
        # Step 4: Get discriminator's prediction on fake images
        # Hint: Use .detach() on fake_imgs to stop gradients flowing to G
        fake_output = None  # TODO
        d_loss_fake = None  # TODO: Calculate loss using criterion
        
        # Step 5: Combine losses and update discriminator
        d_loss = None  # TODO: Sum both losses
        # TODO: Backward pass and optimizer step
        
        # TODO 7: Train Generator
        # Step 1: Zero gradients
        # TODO
        
        # Step 2: Generate new fake images
        z = None  # TODO: Sample new random noise
        fake_imgs = None  # TODO: Pass through G
        
        # Step 3: Get discriminator's opinion
        fake_output = None  # TODO: Pass fake_imgs through D
        
        # Step 4: Calculate generator loss
        # Hint: Generator wants D to output 1 (think fakes are real)
        g_loss = None  # TODO: Use criterion with real_labels (the trick!)
        
        # Step 5: Update generator
        # TODO: Backward pass and optimizer step
        
        # Accumulate losses
        g_loss_epoch += g_loss.item()
        d_loss_epoch += d_loss.item()
    
    # TODO 8: Record average losses
    # Hint: Divide by number of batches
    g_losses.append(None)  # TODO
    d_losses.append(None)  # TODO
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}] | D Loss: {d_losses[-1]:.4f} | G Loss: {g_losses[-1]:.4f}")

print("\nTraining complete!")

# TODO 9: Create visualizations
# Plot 1: Training losses over time
plt.figure(figsize=(10, 5))
# TODO: Plot both g_losses and d_losses
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('GAN Training Losses')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('my_gan_losses.png', dpi=150)
plt.show()

# TODO 10: Generate and display new images
# Hint: Set G to eval mode, use torch.no_grad()
# Generate at least 6 images and display them
# TODO: Your visualization code here

# TODO 11: CHALLENGE - Create a 4x4 grid of generated images
# Hint: Use plt.subplots(4, 4) and loop through axes
# TODO: Your code here

# TODO 12: CHALLENGE - Compare with real images
# Create a figure showing real vs generated side by side
# Can you tell which is which?
# TODO: Your code here

print("\n=== Self-Assessment ===")
print("1. Do your generated images look like circles and squares?")
print("2. Are the losses stable or bouncing around?")
print("3. What happens if you make G or D much bigger?")
print("4. Try changing learning rates - what breaks?")