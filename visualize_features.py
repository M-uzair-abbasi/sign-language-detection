"""
Feature Map Visualization for Sign Language Detection Model.
Visualizes feature maps from the backbone (before RPN) and after RPN stage.
"""

import os
import sys
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from collections import OrderedDict
import glob

from dataset_class import NUM_CLASSES, IDX_TO_CLASS
from train import get_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def get_sample_image(img_size=640):
    """Get a sample test image for visualization."""
    test_dir = os.path.join(DATASET_DIR, "test", "images")
    images = sorted(glob.glob(os.path.join(test_dir, "*.jpg")) +
                    glob.glob(os.path.join(test_dir, "*.png")))

    if not images:
        # Fallback to train images
        train_dir = os.path.join(DATASET_DIR, "train", "images")
        images = sorted(glob.glob(os.path.join(train_dir, "*.jpg")) +
                        glob.glob(os.path.join(train_dir, "*.png")))

    if not images:
        raise FileNotFoundError("No images found in dataset!")

    img_path = images[0]
    image = cv2.imread(img_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, (img_size, img_size))

    # Convert to tensor with normalization
    tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    tensor = (tensor - mean) / std

    return tensor, image_rgb, os.path.basename(img_path)


def visualize_backbone_features(model, image_tensor, save_dir):
    """
    Visualize feature maps from the ResNet50 backbone (BEFORE RPN).
    Shows feature maps at different FPN levels.
    """
    model.eval()

    # Hook into the backbone to get feature maps
    backbone_features = {}

    def hook_fn(name):
        def hook(module, input, output):
            if isinstance(output, dict) or isinstance(output, OrderedDict):
                backbone_features[name] = {k: v.detach().cpu() for k, v in output.items()}
            else:
                backbone_features[name] = output.detach().cpu()
        return hook

    # Register hooks on backbone body (ResNet layers) and FPN
    hooks = []

    # Hook into the backbone body (ResNet50 layers)
    if hasattr(model.backbone, 'body'):
        for name, layer in model.backbone.body.named_children():
            hooks.append(layer.register_forward_hook(hook_fn(f"backbone_{name}")))

    # Hook into FPN
    if hasattr(model.backbone, 'fpn'):
        hooks.append(model.backbone.fpn.register_forward_hook(hook_fn("fpn_output")))

    # Hook into the full backbone output
    hooks.append(model.backbone.register_forward_hook(hook_fn("backbone_output")))

    # Run forward pass
    with torch.no_grad():
        image_tensor = image_tensor.unsqueeze(0).to(DEVICE)
        _ = model(image_tensor)

    # Remove hooks
    for h in hooks:
        h.remove()

    # Plot backbone features (before FPN/RPN)
    print("\nVisualizing backbone (ResNet50) feature maps...")

    backbone_layers = {k: v for k, v in backbone_features.items()
                       if k.startswith("backbone_") and k != "backbone_output"}

    if backbone_layers:
        n_layers = len(backbone_layers)
        fig, axes = plt.subplots(n_layers, 9, figsize=(20, 3 * n_layers))
        if n_layers == 1:
            axes = axes.reshape(1, -1)

        for row, (name, feat) in enumerate(sorted(backbone_layers.items())):
            if isinstance(feat, dict):
                # Take first item
                feat = list(feat.values())[0]

            feat_np = feat[0].numpy()  # First batch item
            n_channels = feat_np.shape[0]

            # Show first 8 channels + mean
            for col in range(8):
                if col < n_channels:
                    channel_map = feat_np[col]
                    axes[row, col].imshow(channel_map, cmap='viridis')
                    axes[row, col].set_title(f"Ch {col}", fontsize=7)
                axes[row, col].axis('off')

            # Mean feature map
            mean_map = feat_np.mean(axis=0)
            axes[row, 8].imshow(mean_map, cmap='hot')
            axes[row, 8].set_title("Mean", fontsize=7)
            axes[row, 8].axis('off')

            axes[row, 0].set_ylabel(name.replace("backbone_", ""),
                                     fontsize=8, rotation=0, labelpad=50)

        plt.suptitle("Backbone (ResNet50) Feature Maps - BEFORE RPN",
                      fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_path = os.path.join(save_dir, "backbone_features_before_rpn.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {save_path}")

    return backbone_features


def visualize_fpn_features(model, image_tensor, save_dir):
    """
    Visualize feature maps from FPN output (input to RPN - AFTER backbone, BEFORE RPN).
    And RPN proposals (AFTER RPN).
    """
    model.eval()

    fpn_features = {}
    rpn_features = {}

    def fpn_hook(module, input, output):
        if isinstance(output, (dict, OrderedDict)):
            fpn_features.update({k: v.detach().cpu() for k, v in output.items()})

    def rpn_hook(module, input, output):
        # RPN output: boxes, losses
        rpn_features['input'] = {k: v.detach().cpu() for k, v in input[0].items()} if isinstance(input[0], (dict, OrderedDict)) else None

    hooks = []
    hooks.append(model.backbone.register_forward_hook(fpn_hook))
    if hasattr(model, 'rpn'):
        hooks.append(model.rpn.register_forward_hook(rpn_hook))

    with torch.no_grad():
        image_tensor_batch = image_tensor.unsqueeze(0).to(DEVICE)
        outputs = model(image_tensor_batch)

    for h in hooks:
        h.remove()

    # Visualize FPN features (these go INTO the RPN)
    if fpn_features:
        n_levels = len(fpn_features)
        fig, axes = plt.subplots(n_levels, 9, figsize=(20, 3 * n_levels))
        if n_levels == 1:
            axes = axes.reshape(1, -1)

        for row, (level_name, feat) in enumerate(sorted(fpn_features.items())):
            feat_np = feat[0].numpy()
            n_channels = feat_np.shape[0]

            for col in range(8):
                if col < n_channels:
                    axes[row, col].imshow(feat_np[col], cmap='viridis')
                    axes[row, col].set_title(f"Ch {col}", fontsize=7)
                axes[row, col].axis('off')

            mean_map = feat_np.mean(axis=0)
            axes[row, 8].imshow(mean_map, cmap='hot')
            axes[row, 8].set_title("Mean", fontsize=7)
            axes[row, 8].axis('off')

            axes[row, 0].set_ylabel(f"FPN {level_name}", fontsize=8,
                                     rotation=0, labelpad=50)

        plt.suptitle("FPN Feature Maps (After Backbone, Input to RPN)",
                      fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_path = os.path.join(save_dir, "fpn_features_before_rpn.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {save_path}")

    # Visualize RPN proposals overlaid on image
    if outputs and len(outputs) > 0:
        pred_boxes = outputs[0]['boxes'].cpu().numpy()
        pred_scores = outputs[0]['scores'].cpu().numpy()
        pred_labels = outputs[0]['labels'].cpu().numpy()

        # Denormalize image for display
        img_display = image_tensor.numpy().transpose(1, 2, 0)
        img_display = img_display * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img_display = np.clip(img_display, 0, 1)

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # Original image
        axes[0].imshow(img_display)
        axes[0].set_title("Input Image", fontsize=12)
        axes[0].axis('off')

        # All proposals (top 50)
        axes[1].imshow(img_display)
        n_show = min(50, len(pred_boxes))
        for i in range(n_show):
            x1, y1, x2, y2 = pred_boxes[i]
            rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                  fill=False, edgecolor='cyan', linewidth=0.5, alpha=0.5)
            axes[1].add_patch(rect)
        axes[1].set_title(f"RPN Proposals (top {n_show})", fontsize=12)
        axes[1].axis('off')

        # Filtered detections
        axes[2].imshow(img_display)
        mask = pred_scores >= 0.3
        for i in range(len(pred_boxes[mask])):
            x1, y1, x2, y2 = pred_boxes[mask][i]
            label = IDX_TO_CLASS.get(pred_labels[mask][i], "?")
            score = pred_scores[mask][i]
            rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                  fill=False, edgecolor='lime', linewidth=2)
            axes[2].add_patch(rect)
            axes[2].text(x1, y1 - 3, f"{label}:{score:.2f}",
                         fontsize=9, color='white',
                         bbox=dict(facecolor='green', alpha=0.7, pad=1))
        axes[2].set_title("Final Detections (After NMS)", fontsize=12)
        axes[2].axis('off')

        plt.suptitle("Detection Pipeline: Input → RPN Proposals → Final Detections",
                      fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_path = os.path.join(save_dir, "rpn_proposals_and_detections.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {save_path}")

    return fpn_features


def visualize_feature_comparison(model, image_tensor, save_dir):
    """
    Create a comparison visualization showing features BEFORE and AFTER RPN stage.
    """
    model.eval()

    # Collect features at different stages
    stage_features = {}

    def make_hook(name):
        def hook(module, input, output):
            if isinstance(output, (dict, OrderedDict)):
                # Take the first pyramid level
                first_key = list(output.keys())[0]
                stage_features[name] = output[first_key].detach().cpu()
            elif isinstance(output, torch.Tensor):
                stage_features[name] = output.detach().cpu()
        return hook

    hooks = []

    # Before FPN (raw backbone output from last ResNet layer)
    if hasattr(model.backbone, 'body'):
        children = list(model.backbone.body.named_children())
        if children:
            last_name, last_layer = children[-1]
            hooks.append(last_layer.register_forward_hook(
                make_hook("Before RPN (Backbone Output)")))

    # After FPN (input to RPN)
    hooks.append(model.backbone.register_forward_hook(
        make_hook("After Backbone+FPN (RPN Input)")))

    with torch.no_grad():
        image_tensor_batch = image_tensor.unsqueeze(0).to(DEVICE)
        _ = model(image_tensor_batch)

    for h in hooks:
        h.remove()

    # Create comparison plot
    if stage_features:
        n_stages = len(stage_features)
        n_channels_show = 16

        fig, axes = plt.subplots(n_stages, n_channels_show + 1,
                                  figsize=(28, 4 * n_stages))
        if n_stages == 1:
            axes = axes.reshape(1, -1)

        for row, (stage_name, feat) in enumerate(stage_features.items()):
            feat_np = feat[0].numpy()

            for col in range(n_channels_show):
                if col < feat_np.shape[0]:
                    axes[row, col].imshow(feat_np[col], cmap='inferno')
                    axes[row, col].set_title(f"Ch{col}", fontsize=6)
                axes[row, col].axis('off')

            # Mean activation map
            mean_feat = feat_np.mean(axis=0)
            axes[row, n_channels_show].imshow(mean_feat, cmap='hot')
            axes[row, n_channels_show].set_title("Mean", fontsize=7, fontweight='bold')
            axes[row, n_channels_show].axis('off')

            axes[row, 0].set_ylabel(stage_name, fontsize=9, rotation=0, labelpad=120)

        plt.suptitle("Feature Maps: Before vs After RPN Stage",
                      fontsize=16, fontweight='bold')
        plt.tight_layout()
        save_path = os.path.join(save_dir, "feature_comparison_before_after_rpn.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {save_path}")


def visualize_activation_heatmaps(model, image_tensor, original_image, save_dir):
    """Create activation heatmaps overlaid on the original image."""
    model.eval()

    backbone_output = {}

    def backbone_hook(module, input, output):
        if isinstance(output, (dict, OrderedDict)):
            backbone_output.update({k: v.detach().cpu() for k, v in output.items()})

    hook = model.backbone.register_forward_hook(backbone_hook)

    with torch.no_grad():
        image_tensor_batch = image_tensor.unsqueeze(0).to(DEVICE)
        _ = model(image_tensor_batch)

    hook.remove()

    if not backbone_output:
        return

    # Create heatmap overlay for each FPN level
    n_levels = len(backbone_output)
    fig, axes = plt.subplots(1, n_levels + 1, figsize=(5 * (n_levels + 1), 5))

    # Original image
    img_display = cv2.resize(original_image, (640, 640))
    axes[0].imshow(img_display)
    axes[0].set_title("Original Image", fontsize=11)
    axes[0].axis('off')

    for i, (level_name, feat) in enumerate(sorted(backbone_output.items()), 1):
        feat_np = feat[0].numpy()
        # Mean activation
        heatmap = feat_np.mean(axis=0)
        # Normalize to [0, 255]
        heatmap = ((heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8) * 255).astype(np.uint8)
        # Resize to image size
        heatmap_resized = cv2.resize(heatmap, (640, 640))
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        # Overlay
        overlay = cv2.addWeighted(img_display, 0.5, heatmap_colored, 0.5, 0)

        axes[i].imshow(overlay)
        axes[i].set_title(f"FPN Level: {level_name}", fontsize=11)
        axes[i].axis('off')

    plt.suptitle("Activation Heatmaps at Different FPN Levels",
                  fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_path = os.path.join(save_dir, "activation_heatmaps.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    feature_dir = os.path.join(OUTPUTS_DIR, "feature_visualizations")
    os.makedirs(feature_dir, exist_ok=True)

    print("=" * 60)
    print("FEATURE MAP VISUALIZATION")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    # Load model
    model_path = os.path.join(MODELS_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        model_path = os.path.join(MODELS_DIR, "final_model.pth")
    if not os.path.exists(model_path):
        print("No trained model found. Using pretrained model for visualization...")
        model = get_model(NUM_CLASSES, pretrained=True)
    else:
        print(f"Loading model from {model_path}")
        model = get_model(NUM_CLASSES, pretrained=False)
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])

    model.to(DEVICE)

    # Get sample image
    image_tensor, original_image, filename = get_sample_image()
    print(f"Using sample image: {filename}")

    # 1. Backbone features (before RPN)
    print("\n1. Visualizing backbone features (before RPN)...")
    visualize_backbone_features(model, image_tensor, feature_dir)

    # 2. FPN features and RPN proposals
    print("\n2. Visualizing FPN features and RPN proposals...")
    visualize_fpn_features(model, image_tensor, feature_dir)

    # 3. Before vs After RPN comparison
    print("\n3. Creating before/after RPN comparison...")
    visualize_feature_comparison(model, image_tensor, feature_dir)

    # 4. Activation heatmaps
    print("\n4. Creating activation heatmaps...")
    visualize_activation_heatmaps(model, image_tensor, original_image, feature_dir)

    print(f"\nAll visualizations saved to: {feature_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
