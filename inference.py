"""
Inference Script for Sign Language Detection.
Runs the trained model on test images and displays
bounding boxes, predicted labels, and confidence scores.
"""

import os
import sys
import glob
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from dataset_class import NUM_CLASSES, IDX_TO_CLASS
from train import get_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CONFIDENCE_THRESHOLD = 0.3

# Color palette for visualization
COLORS = plt.cm.Set3(np.linspace(0, 1, 27))


def load_model(model_path=None):
    """Load trained model."""
    if model_path is None:
        model_path = os.path.join(MODELS_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        model_path = os.path.join(MODELS_DIR, "final_model.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError("No trained model found! Run train.py first.")

    model = get_model(NUM_CLASSES, pretrained=False)
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()
    print(f"Model loaded from {model_path}")
    return model


def preprocess_image(image_path, img_size=640):
    """Load and preprocess a single image for inference."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    original = image.copy()
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize
    resized = cv2.resize(image_rgb, (img_size, img_size))

    # Normalize and convert to tensor
    tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float() / 255.0
    # Apply ImageNet normalization
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    tensor = (tensor - mean) / std

    return tensor, original, image_rgb


def run_inference(model, image_tensor, conf_threshold=0.3):
    """Run inference on a single image tensor."""
    with torch.no_grad():
        image_tensor = image_tensor.unsqueeze(0).to(DEVICE)
        outputs = model(image_tensor)

    output = outputs[0]
    boxes = output['boxes'].cpu().numpy()
    scores = output['scores'].cpu().numpy()
    labels = output['labels'].cpu().numpy()

    # Filter by confidence
    mask = scores >= conf_threshold
    boxes = boxes[mask]
    scores = scores[mask]
    labels = labels[mask]

    return boxes, scores, labels


def visualize_predictions(image_rgb, boxes, scores, labels, title="Prediction",
                          save_path=None, img_size=640):
    """Visualize predictions with bounding boxes, labels, and scores."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    ax.imshow(image_rgb)

    h, w = image_rgb.shape[:2]
    scale_x = w / img_size
    scale_y = h / img_size

    for i in range(len(boxes)):
        # Scale boxes back to original image size
        x1 = boxes[i][0] * scale_x
        y1 = boxes[i][1] * scale_y
        x2 = boxes[i][2] * scale_x
        y2 = boxes[i][3] * scale_y

        label_name = IDX_TO_CLASS.get(labels[i], f"cls_{labels[i]}")
        score = scores[i]
        color = COLORS[labels[i] % len(COLORS)]

        # Draw bounding box
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2, edgecolor=color, facecolor='none'
        )
        ax.add_patch(rect)

        # Draw label with confidence
        label_text = f"{label_name}: {score:.2f}"
        ax.text(
            x1, y1 - 5, label_text,
            fontsize=12, fontweight='bold',
            color='white',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.8)
        )

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    plt.close()


def run_inference_on_test_images():
    """Run inference on all test images and save results."""
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    inference_dir = os.path.join(OUTPUTS_DIR, "inference_results")
    os.makedirs(inference_dir, exist_ok=True)

    # Load model
    model = load_model()

    # Get test images
    test_images_dir = os.path.join(DATASET_DIR, "test", "images")
    image_files = sorted(
        glob.glob(os.path.join(test_images_dir, "*.jpg")) +
        glob.glob(os.path.join(test_images_dir, "*.png"))
    )

    if not image_files:
        print("No test images found!")
        return

    print(f"\nRunning inference on {len(image_files)} test images...")

    results = []
    for img_path in image_files:
        filename = os.path.basename(img_path)
        gt_label = filename.split("_")[0].upper()

        tensor, original, image_rgb = preprocess_image(img_path)
        boxes, scores, labels = run_inference(model, tensor, CONFIDENCE_THRESHOLD)

        # Get top prediction
        if len(labels) > 0:
            pred_label = IDX_TO_CLASS.get(labels[0], "?")
            pred_score = scores[0]
        else:
            pred_label = "None"
            pred_score = 0.0

        results.append({
            'file': filename,
            'gt_label': gt_label,
            'pred_label': pred_label,
            'pred_score': float(pred_score),
            'num_detections': len(labels),
        })

        # Save visualization
        save_path = os.path.join(inference_dir, f"pred_{filename.replace('.jpg', '.png')}")
        title = f"GT: {gt_label} | Pred: {pred_label} ({pred_score:.2f})"
        visualize_predictions(image_rgb, boxes, scores, labels, title, save_path)

    # Create a grid of results
    n_show = min(12, len(image_files))
    cols = 4
    rows = (n_show + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(20, 5 * rows))
    axes = axes.flatten() if rows > 1 else [axes] if cols == 1 else axes.flatten()

    for i in range(n_show):
        img_path = image_files[i]
        filename = os.path.basename(img_path)
        gt_label = filename.split("_")[0].upper()

        tensor, _, image_rgb = preprocess_image(img_path)
        boxes, scores, labels = run_inference(model, tensor, CONFIDENCE_THRESHOLD)

        axes[i].imshow(image_rgb)

        h, w = image_rgb.shape[:2]
        for j in range(len(boxes)):
            x1, y1, x2, y2 = boxes[j] * np.array([w / 640, h / 640, w / 640, h / 640])
            label_name = IDX_TO_CLASS.get(labels[j], "?")
            color = COLORS[labels[j] % len(COLORS)]
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, linewidth=2,
                edgecolor=color, facecolor='none'
            )
            axes[i].add_patch(rect)
            axes[i].text(x1, y1 - 3, f"{label_name}:{scores[j]:.2f}",
                         fontsize=8, color='white',
                         bbox=dict(facecolor=color, alpha=0.7, pad=1))

        pred = IDX_TO_CLASS.get(labels[0], "?") if len(labels) > 0 else "None"
        correct = "✓" if pred == gt_label else "✗"
        axes[i].set_title(f"GT:{gt_label} Pred:{pred} {correct}", fontsize=10)
        axes[i].axis('off')

    # Hide unused subplots
    for i in range(n_show, len(axes)):
        axes[i].axis('off')

    plt.suptitle("Inference Results on Test Images", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(inference_dir, "inference_grid.png"), dpi=150, bbox_inches='tight')
    plt.close()

    # Print summary
    correct = sum(1 for r in results if r['gt_label'] == r['pred_label'])
    total = len(results)
    print(f"\n{'='*60}")
    print(f"INFERENCE RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"Total test images:  {total}")
    print(f"Correct predictions: {correct}/{total} ({100*correct/max(total,1):.1f}%)")
    print(f"Results saved to: {inference_dir}")

    for r in results:
        status = "✓" if r['gt_label'] == r['pred_label'] else "✗"
        print(f"  {status} {r['file']}: GT={r['gt_label']} "
              f"Pred={r['pred_label']} ({r['pred_score']:.3f})")


if __name__ == "__main__":
    run_inference_on_test_images()
