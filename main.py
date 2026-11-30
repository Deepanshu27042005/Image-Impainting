"""
MSE2-DLT-038: Image Inpainting using a Convolutional Autoencoder

Run:
    python main.py

The script:
1. Downloads MNIST.
2. Uses 20,000 training and 2,000 test images.
3. Hides the 10x10 centre patch (rows 9:19, columns 9:19).
4. Trains a small convolutional autoencoder for 12 epochs.
5. Compares mean-fill with autoencoder restoration.
6. Saves a visual grid and an MSE/PSNR bar chart.
"""

import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# -------------------- 1. Settings --------------------

SEED = 42
BATCH_SIZE = 128
EPOCHS = 12
LEARNING_RATE = 0.001
TRAIN_SIZE = 20_000
TEST_SIZE = 2_000
MASK_START = 9
MASK_END = 19

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# -------------------- 2. Prepare data --------------------

transform = transforms.ToTensor()  # Converts image pixels to values between 0 and 1.

train_dataset = datasets.MNIST(
    root="data", train=True, download=True, transform=transform
)
test_dataset = datasets.MNIST(
    root="data", train=False, download=True, transform=transform
)

# Use the exact dataset sizes mentioned in the project brief.
train_dataset = Subset(train_dataset, range(TRAIN_SIZE))
test_dataset = Subset(test_dataset, range(TEST_SIZE))

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True
)
test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False
)


# -------------------- 3. Hide the centre patch --------------------

def make_masked_image(images):
    """Replace the centre 10x10 square with black pixels (zero)."""
    masked = images.clone()
    masked[:, :, MASK_START:MASK_END, MASK_START:MASK_END] = 0.0
    return masked


# -------------------- 4. Build the autoencoder --------------------

class ConvAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder: extracts useful features and reduces image size.
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),       # 28x28 -> 14x14

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),       # 14x14 -> 7x7

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # Decoder: expands the features back to a 28x28 image.
        self.decoder = nn.Sequential(
            nn.Upsample(size=(14, 14), mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Upsample(size=(28, 28), mode="bilinear", align_corners=False),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(16, 1, kernel_size=3, padding=1),
            nn.Sigmoid()           # Output pixel values between 0 and 1.
        )

    def forward(self, x):
        features = self.encoder(x)
        reconstructed = self.decoder(features)
        return reconstructed


model = ConvAutoencoder().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


# -------------------- 5. Train the autoencoder --------------------

print("\nTraining started...")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for clean_images, _ in train_loader:
        clean_images = clean_images.to(device)

        # Input is damaged; target is the original clean image.
        masked_images = make_masked_image(clean_images)
        predicted_images = model(masked_images)

        # Calculate loss only on the missing centre patch.
        # This makes the network focus on inpainting.
        loss = F.mse_loss(
            predicted_images[:, :, MASK_START:MASK_END, MASK_START:MASK_END],
            clean_images[:, :, MASK_START:MASK_END, MASK_START:MASK_END]
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)
    print(f"Epoch [{epoch + 1}/{EPOCHS}], Loss: {average_loss:.6f}")

print("Training completed.")


# -------------------- 6. Mean-fill baseline --------------------

def mean_fill(masked_images):
    """Fill the missing centre using the mean of visible pixels in each image."""
    filled = masked_images.clone()

    # Mean of all visible pixels; the hidden centre is currently zero.
    visible_mask = torch.ones_like(masked_images)
    visible_mask[:, :, MASK_START:MASK_END, MASK_START:MASK_END] = 0.0

    pixel_sum = (masked_images * visible_mask).sum(dim=(1, 2, 3))
    pixel_count = visible_mask.sum(dim=(1, 2, 3))
    image_mean = (pixel_sum / pixel_count).view(-1, 1, 1, 1)

    filled[:, :, MASK_START:MASK_END, MASK_START:MASK_END] = image_mean
    return filled


# -------------------- 7. Test and calculate MSE/PSNR --------------------

def calculate_metrics(restored, original):
    """Calculate MSE and PSNR only inside the missing centre patch."""
    restored_patch = restored[:, :, MASK_START:MASK_END, MASK_START:MASK_END]
    original_patch = original[:, :, MASK_START:MASK_END, MASK_START:MASK_END]

    mse = F.mse_loss(restored_patch, original_patch).item()
    if mse == 0:
        psnr = float("inf")
    else:
        psnr = 10 * np.log10(1.0 / mse)  # Pixel range is 0 to 1.

    return mse, psnr


model.eval()
all_original = []
all_masked = []
all_mean_filled = []
all_autoencoder = []

with torch.no_grad():
    for clean_images, _ in test_loader:
        clean_images = clean_images.to(device)
        masked_images = make_masked_image(clean_images)

        mean_images = mean_fill(masked_images)
        predicted_images = model(masked_images)

        # Keep the visible pixels unchanged; use the model only for the hole.
        restored_images = masked_images.clone()
        restored_images[:, :, MASK_START:MASK_END, MASK_START:MASK_END] = (
            predicted_images[:, :, MASK_START:MASK_END, MASK_START:MASK_END]
        )

        all_original.append(clean_images.cpu())
        all_masked.append(masked_images.cpu())
        all_mean_filled.append(mean_images.cpu())
        all_autoencoder.append(restored_images.cpu())

original = torch.cat(all_original)
masked = torch.cat(all_masked)
mean_images = torch.cat(all_mean_filled)
autoencoder_images = torch.cat(all_autoencoder)

mean_mse, mean_psnr = calculate_metrics(mean_images, original)
ae_mse, ae_psnr = calculate_metrics(autoencoder_images, original)

print("\nTest results (centre patch only):")
print(f"Mean-fill  -> MSE: {mean_mse:.6f}, PSNR: {mean_psnr:.2f} dB")
print(f"Autoencoder -> MSE: {ae_mse:.6f}, PSNR: {ae_psnr:.2f} dB")


# -------------------- 8. Plot the four-column visual grid --------------------

number_of_images = 8
fig, axes = plt.subplots(number_of_images, 4, figsize=(8, 12))
column_titles = ["Original", "Masked Input", "Mean-Fill", "Autoencoder"]

for col, title in enumerate(column_titles):
    axes[0, col].set_title(title)

for row in range(number_of_images):
    images_to_show = [
        original[row, 0],
        masked[row, 0],
        mean_images[row, 0],
        autoencoder_images[row, 0]
    ]

    for col, image in enumerate(images_to_show):
        axes[row, col].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[row, col].axis("off")

plt.tight_layout()
plt.savefig("restoration_grid.png", dpi=150)
plt.show()


# -------------------- 9. Plot MSE and PSNR comparison --------------------

methods = ["Mean-Fill", "Autoencoder"]
mse_values = [mean_mse, ae_mse]
psnr_values = [mean_psnr, ae_psnr]

fig, axes = plt.subplots(1, 2, figsize=(9, 4))

axes[0].bar(methods, mse_values)
axes[0].set_title("MSE Comparison (lower is better)")
axes[0].set_ylabel("MSE")

axes[1].bar(methods, psnr_values)
axes[1].set_title("PSNR Comparison (higher is better)")
axes[1].set_ylabel("PSNR (dB)")

plt.tight_layout()
plt.savefig("metrics_comparison.png", dpi=150)
plt.show()


# -------------------- 10. Save trained model --------------------

torch.save(model.state_dict(), "inpainting_autoencoder.pth")
print("\nSaved:")
print("- restoration_grid.png")
print("- metrics_comparison.png")
print("- inpainting_autoencoder.pth")
