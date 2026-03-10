#!/bin/bash
# Setup script for friend's GPU laptop (RTX 4050)
# Run this once before training

echo "============================================"
echo "  Sign Language Detection - GPU Setup"
echo "============================================"

# Install CUDA-enabled PyTorch first
echo "Installing PyTorch with CUDA support..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install other requirements
echo "Installing other dependencies..."
pip install -r requirements.txt

# Verify GPU
echo ""
echo "Checking GPU..."
python3 -c "
import torch
if torch.cuda.is_available():
    print('GPU detected:', torch.cuda.get_device_name(0))
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f'VRAM: {vram:.1f} GB')
    print('Ready to train!')
else:
    print('ERROR: No GPU detected. Check CUDA installation.')
"

echo ""
echo "============================================"
echo "  Setup complete! Now run:"
echo "  python3 train_gpu.py"
echo "============================================"
