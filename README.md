# MSE2-DLT-038 — Image Inpainting using a Convolutional Autoencoder

## What this project does
- Loads 28x28 MNIST images.
- Hides the centre 10x10 patch (rows 9:19, columns 9:19).
- Trains a small convolutional autoencoder for 12 epochs.
- Compares a spatial mean-fill baseline with the autoencoder.
- Calculates MSE and PSNR on the missing centre patch.
- Saves a four-column visual grid, a metric chart, and model weights.

## Requirements
Python 3.10 or newer is recommended.

## Setup (Windows PowerShell)

```powershell
mkdir image_inpainting_project
cd image_inpainting_project
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks activation, use:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## Run

```powershell
python main.py
```

The first run downloads MNIST. Internet access is required for this first download.

## Files created
- `restoration_grid.png` — Original, masked, mean-fill, and autoencoder outputs.
- `metrics_comparison.png` — MSE and PSNR comparison.
- `inpainting_autoencoder.pth` — Trained model weights.
- `data/` — Downloaded MNIST dataset.

## Important explanation
The network receives the masked image as input and the clean image as its target.
The loss is calculated only over the missing 10x10 centre patch, so training focuses on
predicting the missing area. During final restoration, the known pixels are copied from
the input and only the centre patch is replaced by the network prediction.

Metrics are also calculated only on the missing centre patch. MSE should be lower and
PSNR should be higher for a better restoration.

This is a simple educational inpainting demonstration using MNIST handwritten digits.
If the assessment specifically requires medical images, use the permitted
MedMNIST PneumoniaMNIST dataset instead and update the dataset-loading section.
