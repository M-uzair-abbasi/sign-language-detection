"""
GPU Training Script for Sign Language Detection using Faster R-CNN.
Optimized for RTX 4050 (6GB VRAM) - full dataset, high quality training.
"""

import os
import sys
import time
import json
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset_class import (
    SignLanguageDataset, get_train_transforms, get_val_transforms,
    collate_fn, NUM_CLASSES, CLASSES
)

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# GPU settings
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if DEVICE.type == 'cpu':
    print("WARNING: No GPU detected! Training will be slow on CPU.")
    print("Make sure CUDA PyTorch is installed: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")

# Hyperparameters - high quality settings for RTX 4050 6GB
BATCH_SIZE = 4           # 800px images need more VRAM per image
GRAD_ACCUM_STEPS = 2     # effective batch = 4 * 2 = 8
LEARNING_RATE = 0.005
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
NUM_EPOCHS = 50
IMG_SIZE = 800           # Faster R-CNN native size - higher quality than 640
NUM_WORKERS = 4          # parallel data loading
USE_AMP = True           # mixed precision - 2x faster, less VRAM


def get_model(num_classes, pretrained=True):
    if pretrained:
        model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
    else:
        model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def train_one_epoch(model, optimizer, scaler, data_loader, device, epoch):
    model.train()
    total_loss = 0
    loss_components = {'loss_classifier': 0, 'loss_box_reg': 0,
                       'loss_objectness': 0, 'loss_rpn_box_reg': 0}
    n_batches = 0
    optimizer.zero_grad()

    progress = tqdm(data_loader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS} [Train]")
    for batch_idx, (images, targets) in enumerate(progress):
        images = list(img.to(device) for img in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # Skip batches with no annotations
        valid = [i for i, t in enumerate(targets) if len(t['boxes']) > 0]
        if not valid:
            continue
        images = [images[i] for i in valid]
        targets = [targets[i] for i in valid]

        with autocast(enabled=USE_AMP):
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            losses = losses / GRAD_ACCUM_STEPS

        scaler.scale(losses).backward()

        if (batch_idx + 1) % GRAD_ACCUM_STEPS == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        batch_loss = losses.item() * GRAD_ACCUM_STEPS
        total_loss += batch_loss
        n_batches += 1

        for k in loss_components:
            if k in loss_dict:
                loss_components[k] += loss_dict[k].item()

        progress.set_postfix(loss=f"{batch_loss:.4f}")

    n_batches = max(n_batches, 1)
    return total_loss / n_batches, {k: v / n_batches for k, v in loss_components.items()}


@torch.no_grad()
def validate(model, data_loader, device):
    model.train()  # keep train mode to compute losses
    total_loss = 0
    n_batches = 0

    progress = tqdm(data_loader, desc="Validation")
    for images, targets in progress:
        images = list(img.to(device) for img in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        valid = [i for i, t in enumerate(targets) if len(t['boxes']) > 0]
        if not valid:
            continue
        images = [images[i] for i in valid]
        targets = [targets[i] for i in valid]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        total_loss += losses.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def plot_training_history(history, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history['train_loss'], label='Train Loss', marker='o', markersize=3)
    axes[0].plot(history['val_loss'], label='Val Loss', marker='s', markersize=3)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for key in ['loss_classifier', 'loss_box_reg', 'loss_objectness', 'loss_rpn_box_reg']:
        if key in history:
            axes[1].plot(history[key], label=key, marker='o', markersize=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Loss Components')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training curves saved to {save_path}")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    print("=" * 60)
    print("SIGN LANGUAGE DETECTION - GPU TRAINING")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    if DEVICE.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"Classes: {NUM_CLASSES} (26 letters + background)")
    print(f"Batch size: {BATCH_SIZE} (effective: {BATCH_SIZE * GRAD_ACCUM_STEPS} with grad accum)")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Image size: {IMG_SIZE}px (high quality)")
    print(f"Mixed precision (AMP): {USE_AMP}")
    print("=" * 60)

    # Load datasets
    print("\nLoading datasets...")
    train_dataset = SignLanguageDataset(
        root_dir=os.path.join(DATASET_DIR, "train"),
        transforms=get_train_transforms(IMG_SIZE),
        img_size=IMG_SIZE,
    )
    val_dataset = SignLanguageDataset(
        root_dir=os.path.join(DATASET_DIR, "val"),
        transforms=get_val_transforms(IMG_SIZE),
        img_size=IMG_SIZE,
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, collate_fn=collate_fn,
        pin_memory=True if DEVICE.type == 'cuda' else False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, collate_fn=collate_fn,
        pin_memory=True if DEVICE.type == 'cuda' else False,
    )

    print(f"Train: {len(train_dataset)} images | Val: {len(val_dataset)} images")

    # Load model
    print("\nLoading pretrained Faster R-CNN ResNet50-FPN...")
    model = get_model(NUM_CLASSES, pretrained=True)
    model.to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params, lr=LEARNING_RATE, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY
    )
    # CosineAnnealingLR: smoothly decays LR over all epochs (better than StepLR)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)
    scaler = GradScaler(enabled=USE_AMP)

    # Training history
    history = {
        'train_loss': [], 'val_loss': [],
        'loss_classifier': [], 'loss_box_reg': [],
        'loss_objectness': [], 'loss_rpn_box_reg': [],
        'lr': [],
    }

    best_val_loss = float('inf')
    best_epoch = 0

    print(f"\nStarting training for {NUM_EPOCHS} epochs on {DEVICE}...\n")
    start_time = time.time()

    for epoch in range(NUM_EPOCHS):
        epoch_start = time.time()

        train_loss, loss_components = train_one_epoch(
            model, optimizer, scaler, train_loader, DEVICE, epoch
        )
        val_loss = validate(model, val_loader, DEVICE)

        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['lr'].append(current_lr)
        for k in loss_components:
            history[k].append(loss_components[k])

        epoch_time = time.time() - epoch_start
        elapsed = time.time() - start_time
        remaining = (elapsed / (epoch + 1)) * (NUM_EPOCHS - epoch - 1)

        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"LR: {current_lr:.6f} | Time: {epoch_time:.1f}s | "
              f"ETA: {remaining/60:.1f}min")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'train_loss': train_loss,
                'num_classes': NUM_CLASSES,
            }, os.path.join(MODELS_DIR, "best_model.pth"))
            print(f"  -> Saved best model (val_loss: {val_loss:.4f})")

        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'train_loss': train_loss,
                'num_classes': NUM_CLASSES,
            }, os.path.join(MODELS_DIR, f"checkpoint_epoch{epoch+1}.pth"))

        # Save training history after each epoch
        with open(os.path.join(OUTPUTS_DIR, "training_history.json"), 'w') as f:
            json.dump(history, f, indent=2)

    total_time = time.time() - start_time

    # Save final model
    torch.save({
        'epoch': NUM_EPOCHS - 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': history['val_loss'][-1],
        'train_loss': history['train_loss'][-1],
        'num_classes': NUM_CLASSES,
    }, os.path.join(MODELS_DIR, "final_model.pth"))

    # Save training curves
    plot_training_history(history, os.path.join(OUTPUTS_DIR, "training_curves.png"))

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Total training time: {total_time / 60:.1f} minutes")
    print(f"Best model at epoch {best_epoch} with val_loss: {best_val_loss:.4f}")
    print(f"Models saved in: {MODELS_DIR}")
    print(f"  - best_model.pth  (use this for inference)")
    print(f"  - final_model.pth")
    print("=" * 60)
    print("\nNext step: Copy best_model.pth back to your laptop!")


if __name__ == "__main__":
    main()
