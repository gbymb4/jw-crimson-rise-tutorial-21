# -*- coding: utf-8 -*-
"""
Created on Wed Oct 22 16:49:25 2025

@author: taske
"""

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

# Generate simple dataset: circles and squares
def create_shapes_dataset(n_samples=1000):
    data = []
    for _ in range(n_samples):
        img = torch.zeros(28, 28)
        if np.random.rand() > 0.5:
            # Circle
            center = (14, 14)
            radius = np.random.randint(6, 10)
            y, x = torch.meshgrid(torch.arange(28), torch.arange(28), indexing='ij')
            mask = (x - center[0])**2 + (y - center[1])**2 <= radius**2
            img[mask] = 1.0
        else:
            # Square
            size = np.random.randint(10, 18)
            start = (14 - size//2, 14 - size//2)
            img[start[0]:start[0]+size, start[1]:start[1]+size] = 1.0
        data.append(img)
    return torch.stack(data).unsqueeze(1)

# Improved Generator with BatchNorm and deeper architecture
class Generator(nn.Module):
    def __init__(self, noise_dim=100):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 28*28),
            nn.Tanh()
        )
    
    def forward(self, z):
        return self.net(z).view(-1, 1, 28, 28)

# Improved Discriminator with Dropout for stability
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.net(x)

# Training setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
noise_dim = 100
batch_size = 64
epochs = 100

# Create data and normalize to [-1, 1] for Tanh output
real_data = create_shapes_dataset(1500)
real_data = real_data * 2 - 1  # Scale from [0,1] to [-1,1]
dataloader = DataLoader(TensorDataset(real_data), batch_size=batch_size, shuffle=True)

# Initialize networks
G = Generator(noise_dim).to(device)
D = Discriminator().to(device)

# Apply weight initialization
def weights_init(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

G.apply(weights_init)
D.apply(weights_init)

# Optimizers with better hyperparameters
opt_G = optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
opt_D = optim.Adam(D.parameters(), lr=0.0002, betas=(0.5, 0.999))

criterion = nn.BCELoss()

# Track losses and discriminator accuracy
g_losses, d_losses = [], []
d_real_acc, d_fake_acc = [], []

print("Starting Improved GAN Training...")
print(f"Generator parameters: {sum(p.numel() for p in G.parameters())}")
print(f"Discriminator parameters: {sum(p.numel() for p in D.parameters())}")
print(f"Training on: {device}\n")

for epoch in range(epochs):
    g_loss_epoch, d_loss_epoch = 0, 0
    real_acc_epoch, fake_acc_epoch = 0, 0
    
    for real_imgs, in dataloader:
        real_imgs = real_imgs.to(device)
        batch_size_current = real_imgs.size(0)
        
        # Label smoothing for more stable training
        real_labels = torch.ones(batch_size_current, 1, device=device) * 0.9
        fake_labels = torch.zeros(batch_size_current, 1, device=device)
        
        # Train Discriminator
        opt_D.zero_grad()
        
        # Real images
        real_output = D(real_imgs)
        d_loss_real = criterion(real_output, real_labels)
        
        # Fake images
        z = torch.randn(batch_size_current, noise_dim, device=device)
        fake_imgs = G(z)
        fake_output = D(fake_imgs.detach())
        d_loss_fake = criterion(fake_output, fake_labels)
        
        # Total discriminator loss
        d_loss = d_loss_real + d_loss_fake
        d_loss.backward()
        opt_D.step()
        
        # Train Generator
        opt_G.zero_grad()
        
        z = torch.randn(batch_size_current, noise_dim, device=device)
        fake_imgs = G(z)
        fake_output = D(fake_imgs)
        
        g_loss = criterion(fake_output, torch.ones(batch_size_current, 1, device=device))
        g_loss.backward()
        opt_G.step()
        
        # Track metrics
        g_loss_epoch += g_loss.item()
        d_loss_epoch += d_loss.item()
        real_acc_epoch += (real_output > 0.5).float().mean().item()
        fake_acc_epoch += (fake_output < 0.5).float().mean().item()
    
    # Record average metrics
    n_batches = len(dataloader)
    g_losses.append(g_loss_epoch / n_batches)
    d_losses.append(d_loss_epoch / n_batches)
    d_real_acc.append(real_acc_epoch / n_batches)
    d_fake_acc.append(fake_acc_epoch / n_batches)
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}]")
        print(f"  D Loss: {d_losses[-1]:.4f} | G Loss: {g_losses[-1]:.4f}")
        print(f"  D Real Acc: {d_real_acc[-1]:.2%} | D Fake Acc: {d_fake_acc[-1]:.2%}")

print("\nTraining complete!")

# Generate and visualize results
fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

# Plot losses
ax1 = fig.add_subplot(gs[0, :2])
ax1.plot(g_losses, label='Generator', color='blue', linewidth=2)
ax1.plot(d_losses, label='Discriminator', color='red', linewidth=2)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training Losses Over Time')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot discriminator accuracy
ax2 = fig.add_subplot(gs[0, 2:])
ax2.plot(d_real_acc, label='Real Acc', color='green', linewidth=2)
ax2.plot(d_fake_acc, label='Fake Acc', color='orange', linewidth=2)
ax2.axhline(y=0.5, color='gray', linestyle='--', label='Random Guess')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.set_title('Discriminator Accuracy')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Show real images
real_display = (real_data[:2].cpu() + 1) / 2  # Convert back to [0,1]
ax3 = fig.add_subplot(gs[1, 0])
ax3.imshow(real_display[0].squeeze(), cmap='gray', vmin=0, vmax=1)
ax3.set_title('Real: Square')
ax3.axis('off')

ax4 = fig.add_subplot(gs[1, 1])
ax4.imshow(real_display[1].squeeze(), cmap='gray', vmin=0, vmax=1)
ax4.set_title('Real: Circle')
ax4.axis('off')

# Generate fake images
G.eval()
with torch.no_grad():
    z = torch.randn(6, noise_dim, device=device)
    generated = G(z).cpu()
    generated = (generated + 1) / 2  # Convert to [0,1]

positions = [(1, 2), (1, 3), (2, 0), (2, 1), (2, 2), (2, 3)]
for idx, (row, col) in enumerate(positions):
    ax = fig.add_subplot(gs[row, col])
    ax.imshow(generated[idx].squeeze(), cmap='gray', vmin=0, vmax=1)
    ax.set_title(f'Generated {idx+1}')
    ax.axis('off')

plt.suptitle('GAN Training Results', fontsize=16, y=0.98)
plt.savefig('gan_results.png', dpi=150, bbox_inches='tight')
plt.show()

# Generate a larger grid of samples
fig, axes = plt.subplots(4, 6, figsize=(12, 8))
with torch.no_grad():
    z = torch.randn(24, noise_dim, device=device)
    generated_grid = G(z).cpu()
    generated_grid = (generated_grid + 1) / 2

for idx, ax in enumerate(axes.flat):
    ax.imshow(generated_grid[idx].squeeze(), cmap='gray', vmin=0, vmax=1)
    ax.axis('off')

plt.suptitle('Gallery of Generated Images', fontsize=14, y=0.99)
plt.tight_layout()
plt.savefig('gan_grid.png', dpi=150, bbox_inches='tight')
plt.show()

# Analysis
print("\n" + "="*50)
print("TRAINING ANALYSIS")
print("="*50)
print(f"Final Generator Loss: {g_losses[-1]:.4f}")
print(f"Final Discriminator Loss: {d_losses[-1]:.4f}")
print(f"Final D Real Accuracy: {d_real_acc[-1]:.2%}")
print(f"Final D Fake Accuracy: {d_fake_acc[-1]:.2%}")
print(f"\nIdeal scenario:")
print(f"  - Both losses around 0.69 (log(2))")
print(f"  - Both accuracies around 50%")
print(f"  - This means perfect balance: generator fooling discriminator!")
print("="*50)