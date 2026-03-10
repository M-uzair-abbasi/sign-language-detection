"""
Custom PyTorch Dataset Class for Sign Language Detection.
Loads images and Pascal VOC XML annotations for Faster R-CNN training.
Applies preprocessing and data augmentation using albumentations.
"""

import os
import glob
import torch
import numpy as np
import cv2
import xml.etree.ElementTree as ET
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


# Class mapping: A=1, B=2, ..., Z=26 (0 reserved for background)
CLASSES = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
CLASS_TO_IDX = {cls: idx + 1 for idx, cls in enumerate(CLASSES)}
IDX_TO_CLASS = {idx + 1: cls for idx, cls in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES) + 1  # +1 for background


def parse_voc_xml(xml_path):
    """Parse Pascal VOC XML annotation file."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)

    boxes = []
    labels = []

    for obj in root.findall("object"):
        name = obj.find("name").text.upper()
        if name not in CLASS_TO_IDX:
            continue

        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)

        # Ensure valid box
        if xmax > xmin and ymax > ymin:
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(CLASS_TO_IDX[name])

    return boxes, labels, (width, height)


def get_train_transforms(img_size=640):
    """Training augmentation pipeline."""
    return A.Compose([
        # NO HorizontalFlip - flipped hands = different letters in sign language
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.6),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=30, val_shift_limit=20, p=0.4),
        A.CLAHE(clip_limit=3.0, p=0.3),
        A.GaussNoise(std_range=(0.02, 0.1), p=0.3),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.MotionBlur(blur_limit=5, p=0.15),
        A.Rotate(limit=15, p=0.4),          # small rotation - hands tilt slightly
        A.RandomScale(scale_limit=0.15, p=0.3),
        A.CoarseDropout(max_holes=4, max_height=30, max_width=30, p=0.2),  # simulates partial occlusion
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(
        format='pascal_voc',
        label_fields=['labels'],
        min_visibility=0.3,
    ))


def get_val_transforms(img_size=640):
    """Validation/test transform pipeline (no augmentation)."""
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(
        format='pascal_voc',
        label_fields=['labels'],
        min_visibility=0.3,
    ))


class SignLanguageDataset(Dataset):
    """
    Custom PyTorch Dataset for Sign Language Detection.

    Loads images and their corresponding Pascal VOC XML annotations.
    Supports data augmentation via albumentations.

    Args:
        root_dir: Path to split directory (e.g., dataset/train)
        transforms: Albumentations transform pipeline
        img_size: Target image size for resizing
    """

    def __init__(self, root_dir, transforms=None, img_size=640):
        self.root_dir = root_dir
        self.images_dir = os.path.join(root_dir, "images")
        self.annotations_dir = os.path.join(root_dir, "annotations")
        self.transforms = transforms
        self.img_size = img_size

        # Collect all image files
        self.image_files = sorted(
            glob.glob(os.path.join(self.images_dir, "*.jpg")) +
            glob.glob(os.path.join(self.images_dir, "*.png")) +
            glob.glob(os.path.join(self.images_dir, "*.jpeg"))
        )

        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {self.images_dir}")

        print(f"Loaded {len(self.image_files)} images from {root_dir}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # Load image
        img_path = self.image_files[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load annotation
        filename = os.path.basename(img_path)
        xml_filename = os.path.splitext(filename)[0] + ".xml"
        xml_path = os.path.join(self.annotations_dir, xml_filename)

        if os.path.exists(xml_path):
            boxes, labels, _ = parse_voc_xml(xml_path)
        else:
            # If no annotation, use full image with label from filename
            h, w = image.shape[:2]
            label_str = filename.split("_")[0].upper()
            if label_str in CLASS_TO_IDX:
                boxes = [[w * 0.2, h * 0.1, w * 0.8, h * 0.9]]
                labels = [CLASS_TO_IDX[label_str]]
            else:
                boxes = []
                labels = []

        # Convert to numpy arrays
        if len(boxes) > 0:
            boxes = np.array(boxes, dtype=np.float32)
            labels = np.array(labels, dtype=np.int64)
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.array([], dtype=np.int64)

        # Clip boxes to image boundaries
        h, w = image.shape[:2]
        if len(boxes) > 0:
            boxes[:, 0] = np.clip(boxes[:, 0], 0, w - 1)
            boxes[:, 1] = np.clip(boxes[:, 1], 0, h - 1)
            boxes[:, 2] = np.clip(boxes[:, 2], 1, w)
            boxes[:, 3] = np.clip(boxes[:, 3], 1, h)

        # Apply transforms
        if self.transforms is not None and len(boxes) > 0:
            transformed = self.transforms(
                image=image,
                bboxes=boxes.tolist(),
                labels=labels.tolist(),
            )
            image = transformed['image']
            boxes = np.array(transformed['bboxes'], dtype=np.float32) if transformed['bboxes'] else np.zeros((0, 4), dtype=np.float32)
            labels = np.array(transformed['labels'], dtype=np.int64) if transformed['labels'] else np.array([], dtype=np.int64)
        elif self.transforms is not None:
            transformed = self.transforms(
                image=image,
                bboxes=[],
                labels=[],
            )
            image = transformed['image']

        # Create target dict for Faster R-CNN
        target = {
            'boxes': torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            'labels': torch.as_tensor(labels, dtype=torch.int64),
            'image_id': torch.tensor([idx]),
            'area': torch.tensor([], dtype=torch.float32),
            'iscrowd': torch.zeros((len(labels),), dtype=torch.int64),
        }

        # Calculate area
        if len(boxes) > 0:
            target['area'] = (target['boxes'][:, 3] - target['boxes'][:, 1]) * \
                             (target['boxes'][:, 2] - target['boxes'][:, 0])

        # Ensure image is a tensor
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0

        return image, target


def collate_fn(batch):
    """Custom collate function for DataLoader (handles variable size targets)."""
    return tuple(zip(*batch))


def get_data_loaders(dataset_dir, batch_size=4, img_size=640, num_workers=2):
    """Create train, val, and test data loaders."""
    train_dataset = SignLanguageDataset(
        root_dir=os.path.join(dataset_dir, "train"),
        transforms=get_train_transforms(img_size),
        img_size=img_size,
    )

    val_dataset = SignLanguageDataset(
        root_dir=os.path.join(dataset_dir, "val"),
        transforms=get_val_transforms(img_size),
        img_size=img_size,
    )

    test_dataset = SignLanguageDataset(
        root_dir=os.path.join(dataset_dir, "test"),
        transforms=get_val_transforms(img_size),
        img_size=img_size,
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader
