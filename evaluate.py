"""
Evaluation Script for Sign Language Detection Model.
Computes mAP, precision, recall, F1-score, and per-class metrics.
"""

import os
import sys
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm import tqdm

from dataset_class import (
    SignLanguageDataset, get_val_transforms, collate_fn,
    NUM_CLASSES, CLASSES, IDX_TO_CLASS
)
from train import get_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IOU_THRESHOLD = 0.5
CONFIDENCE_THRESHOLD = 0.3


def compute_iou(box1, box2):
    """Compute IoU between two bounding boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / max(union, 1e-6)


def compute_ap(recalls, precisions):
    """Compute Average Precision using 11-point interpolation."""
    ap = 0.0
    for t in np.arange(0, 1.1, 0.1):
        precisions_above = [p for r, p in zip(recalls, precisions) if r >= t]
        if precisions_above:
            ap += max(precisions_above)
    return ap / 11.0


def evaluate_model(model, data_loader, device, iou_threshold=0.5, conf_threshold=0.3):
    """
    Evaluate model on dataset and compute detection metrics.

    Returns:
        metrics: dict with mAP, per-class AP, precision, recall, F1
        all_predictions: list of predictions for visualization
    """
    model.eval()

    # Collect all predictions and ground truths per class
    class_predictions = defaultdict(list)  # class_id -> [(confidence, is_tp)]
    class_gt_count = defaultdict(int)      # class_id -> count

    all_predictions = []

    with torch.no_grad():
        for images, targets in tqdm(data_loader, desc="Evaluating"):
            images = list(img.to(device) for img in images)
            outputs = model(images)

            for i, (output, target) in enumerate(zip(outputs, targets)):
                pred_boxes = output['boxes'].cpu().numpy()
                pred_scores = output['scores'].cpu().numpy()
                pred_labels = output['labels'].cpu().numpy()

                gt_boxes = target['boxes'].numpy()
                gt_labels = target['labels'].numpy()

                # Filter by confidence
                mask = pred_scores >= conf_threshold
                pred_boxes = pred_boxes[mask]
                pred_scores = pred_scores[mask]
                pred_labels = pred_labels[mask]

                # Count ground truths
                for gl in gt_labels:
                    class_gt_count[gl] += 1

                # Match predictions to ground truths
                gt_matched = set()

                # Sort predictions by confidence (descending)
                sorted_idx = np.argsort(-pred_scores)
                pred_boxes = pred_boxes[sorted_idx]
                pred_scores = pred_scores[sorted_idx]
                pred_labels = pred_labels[sorted_idx]

                for j in range(len(pred_boxes)):
                    best_iou = 0
                    best_gt_idx = -1

                    for k in range(len(gt_boxes)):
                        if k in gt_matched:
                            continue
                        if pred_labels[j] != gt_labels[k]:
                            continue
                        iou = compute_iou(pred_boxes[j], gt_boxes[k])
                        if iou > best_iou:
                            best_iou = iou
                            best_gt_idx = k

                    is_tp = best_iou >= iou_threshold and best_gt_idx >= 0
                    if is_tp:
                        gt_matched.add(best_gt_idx)

                    class_predictions[pred_labels[j]].append(
                        (pred_scores[j], is_tp)
                    )

                all_predictions.append({
                    'pred_boxes': pred_boxes.tolist(),
                    'pred_scores': pred_scores.tolist(),
                    'pred_labels': pred_labels.tolist(),
                    'gt_boxes': gt_boxes.tolist(),
                    'gt_labels': gt_labels.tolist(),
                })

    # Compute per-class AP
    per_class_ap = {}
    per_class_metrics = {}

    for cls_id in range(1, NUM_CLASSES):
        preds = class_predictions.get(cls_id, [])
        n_gt = class_gt_count.get(cls_id, 0)

        if n_gt == 0 and len(preds) == 0:
            continue

        if n_gt == 0:
            per_class_ap[cls_id] = 0.0
            per_class_metrics[cls_id] = {
                'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'ap': 0.0, 'n_gt': 0
            }
            continue

        # Sort by confidence
        preds.sort(key=lambda x: -x[0])

        tp_cumsum = 0
        fp_cumsum = 0
        precisions = []
        recalls = []

        for conf, is_tp in preds:
            if is_tp:
                tp_cumsum += 1
            else:
                fp_cumsum += 1

            precision = tp_cumsum / (tp_cumsum + fp_cumsum)
            recall = tp_cumsum / n_gt
            precisions.append(precision)
            recalls.append(recall)

        ap = compute_ap(recalls, precisions)
        per_class_ap[cls_id] = ap

        # Final precision/recall/F1
        final_precision = precisions[-1] if precisions else 0
        final_recall = recalls[-1] if recalls else 0
        f1 = 2 * final_precision * final_recall / max(final_precision + final_recall, 1e-6)

        per_class_metrics[cls_id] = {
            'precision': final_precision,
            'recall': final_recall,
            'f1': f1,
            'ap': ap,
            'n_gt': n_gt,
        }

    # Compute mAP
    ap_values = list(per_class_ap.values())
    mAP = np.mean(ap_values) if ap_values else 0.0

    # Overall metrics
    total_tp = sum(1 for preds in class_predictions.values()
                   for _, is_tp in preds if is_tp)
    total_fp = sum(1 for preds in class_predictions.values()
                   for _, is_tp in preds if not is_tp)
    total_gt = sum(class_gt_count.values())

    overall_precision = total_tp / max(total_tp + total_fp, 1)
    overall_recall = total_tp / max(total_gt, 1)
    overall_f1 = 2 * overall_precision * overall_recall / max(overall_precision + overall_recall, 1e-6)

    metrics = {
        'mAP': float(mAP),
        'mAP@0.5': float(mAP),
        'overall_precision': float(overall_precision),
        'overall_recall': float(overall_recall),
        'overall_f1': float(overall_f1),
        'total_predictions': total_tp + total_fp,
        'total_ground_truths': total_gt,
        'true_positives': total_tp,
        'false_positives': total_fp,
        'per_class': {},
    }

    for cls_id, m in per_class_metrics.items():
        cls_name = IDX_TO_CLASS.get(cls_id, f"class_{cls_id}")
        metrics['per_class'][cls_name] = m

    return metrics, all_predictions


def plot_metrics(metrics, save_dir):
    """Plot evaluation metrics and save."""
    # Per-class AP bar chart
    per_class = metrics.get('per_class', {})
    if per_class:
        classes = sorted(per_class.keys())
        aps = [per_class[c]['ap'] for c in classes]

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # AP per class
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(classes)))
        axes[0].bar(classes, aps, color=colors)
        axes[0].set_xlabel('Class')
        axes[0].set_ylabel('Average Precision')
        axes[0].set_title(f'Per-Class AP (mAP@0.5: {metrics["mAP"]:.3f})')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].set_ylim(0, 1.05)
        axes[0].axhline(y=metrics['mAP'], color='r', linestyle='--',
                         label=f'mAP={metrics["mAP"]:.3f}')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3, axis='y')

        # Precision, Recall, F1 per class
        precisions = [per_class[c]['precision'] for c in classes]
        recalls = [per_class[c]['recall'] for c in classes]
        f1s = [per_class[c]['f1'] for c in classes]

        x = np.arange(len(classes))
        w = 0.25
        axes[1].bar(x - w, precisions, w, label='Precision', alpha=0.8)
        axes[1].bar(x, recalls, w, label='Recall', alpha=0.8)
        axes[1].bar(x + w, f1s, w, label='F1-Score', alpha=0.8)
        axes[1].set_xlabel('Class')
        axes[1].set_ylabel('Score')
        axes[1].set_title('Per-Class Precision, Recall, F1')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(classes, rotation=45)
        axes[1].legend()
        axes[1].set_ylim(0, 1.05)
        axes[1].grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "evaluation_metrics.png"), dpi=150, bbox_inches='tight')
        plt.close()

    # Confusion-style summary
    fig, ax = plt.subplots(figsize=(8, 5))
    metric_names = ['mAP@0.5', 'Precision', 'Recall', 'F1-Score']
    metric_values = [
        metrics['mAP'], metrics['overall_precision'],
        metrics['overall_recall'], metrics['overall_f1']
    ]
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#F44336']
    bars = ax.bar(metric_names, metric_values, color=colors, edgecolor='black', linewidth=0.5)

    for bar, val in zip(bars, metric_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', va='bottom', fontweight='bold')

    ax.set_ylim(0, 1.2)
    ax.set_ylabel('Score')
    ax.set_title('Overall Model Performance')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "overall_metrics.png"), dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Evaluation plots saved to {save_dir}")


def main():
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    print("=" * 60)
    print("SIGN LANGUAGE DETECTION - EVALUATION")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    # Load model
    model_path = os.path.join(MODELS_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        model_path = os.path.join(MODELS_DIR, "final_model.pth")
    if not os.path.exists(model_path):
        print("No trained model found! Please run train.py first.")
        sys.exit(1)

    print(f"Loading model from {model_path}")
    model = get_model(NUM_CLASSES, pretrained=False)
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)

    # Load test dataset
    test_dataset = SignLanguageDataset(
        root_dir=os.path.join(DATASET_DIR, "test"),
        transforms=get_val_transforms(640),
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=4, shuffle=False,
        num_workers=2, collate_fn=collate_fn
    )

    # Evaluate
    print("\nEvaluating on test set...")
    metrics, predictions = evaluate_model(
        model, test_loader, DEVICE,
        iou_threshold=IOU_THRESHOLD,
        conf_threshold=CONFIDENCE_THRESHOLD
    )

    # Print results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"mAP@0.5:          {metrics['mAP']:.4f}")
    print(f"Overall Precision: {metrics['overall_precision']:.4f}")
    print(f"Overall Recall:    {metrics['overall_recall']:.4f}")
    print(f"Overall F1-Score:  {metrics['overall_f1']:.4f}")
    print(f"True Positives:    {metrics['true_positives']}")
    print(f"False Positives:   {metrics['false_positives']}")
    print(f"Total GT:          {metrics['total_ground_truths']}")

    if metrics['per_class']:
        print(f"\n{'Class':<8} {'AP':<8} {'Prec':<8} {'Recall':<8} {'F1':<8} {'GT':<5}")
        print("-" * 45)
        for cls_name in sorted(metrics['per_class'].keys()):
            m = metrics['per_class'][cls_name]
            print(f"{cls_name:<8} {m['ap']:<8.3f} {m['precision']:<8.3f} "
                  f"{m['recall']:<8.3f} {m['f1']:<8.3f} {m['n_gt']:<5}")

    # Save metrics
    with open(os.path.join(OUTPUTS_DIR, "evaluation_metrics.json"), 'w') as f:
        json.dump(metrics, f, indent=2)

    # Plot metrics
    plot_metrics(metrics, OUTPUTS_DIR)

    print(f"\nResults saved to {OUTPUTS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
