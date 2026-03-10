"""
Offline Data Augmentation Script for Sign Language Detection.
Takes existing images + annotations and generates augmented copies
to multiply the dataset size before training.

Usage: python augment_dataset.py
"""

import os
import glob
import cv2
import numpy as np
import xml.etree.ElementTree as ET
import albumentations as A
from copy import deepcopy
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# How many augmented copies per original image
AUGMENT_COPIES = 8  # 17 images x 8 = 136 per class (+ 17 originals = 153 total)


def parse_voc_xml(xml_path):
    """Parse VOC XML and return boxes, labels, and image size."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)

    boxes = []
    labels = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)
        if xmax > xmin and ymax > ymin:
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(name)

    return boxes, labels, (width, height)


def create_voc_xml(filename, img_shape, boxes, labels):
    """Create a Pascal VOC XML annotation string."""
    h, w = img_shape[:2]
    c = img_shape[2] if len(img_shape) > 2 else 3

    ann = ET.Element('annotation')

    fn_el = ET.SubElement(ann, 'filename')
    fn_el.text = filename

    size_el = ET.SubElement(ann, 'size')
    ET.SubElement(size_el, 'width').text = str(w)
    ET.SubElement(size_el, 'height').text = str(h)
    ET.SubElement(size_el, 'depth').text = str(c)

    for box, label in zip(boxes, labels):
        obj = ET.SubElement(ann, 'object')
        ET.SubElement(obj, 'name').text = label
        ET.SubElement(obj, 'difficult').text = '0'

        bndbox = ET.SubElement(obj, 'bndbox')
        ET.SubElement(bndbox, 'xmin').text = str(int(round(box[0])))
        ET.SubElement(bndbox, 'ymin').text = str(int(round(box[1])))
        ET.SubElement(bndbox, 'xmax').text = str(int(round(box[2])))
        ET.SubElement(bndbox, 'ymax').text = str(int(round(box[3])))

    return ann


def get_augmentation_pipelines():
    """Return a list of different augmentation pipelines for variety."""
    bbox_params = A.BboxParams(
        format='pascal_voc',
        label_fields=['labels'],
        min_visibility=0.3,
    )

    pipelines = [
        # 1: Brightness + contrast change
        A.Compose([
            A.RandomBrightnessContrast(brightness_limit=0.4, contrast_limit=0.4, p=1.0),
        ], bbox_params=bbox_params),

        # 2: Color shift
        A.Compose([
            A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=40, val_shift_limit=30, p=1.0),
        ], bbox_params=bbox_params),

        # 3: Small rotation + brightness
        A.Compose([
            A.Rotate(limit=15, p=1.0),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
        ], bbox_params=bbox_params),

        # 4: Gaussian noise + blur (simulates bad camera)
        A.Compose([
            A.GaussNoise(std_range=(0.03, 0.12), p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=0.5),
        ], bbox_params=bbox_params),

        # 5: CLAHE + color jitter (different lighting)
        A.Compose([
            A.CLAHE(clip_limit=4.0, p=1.0),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.3, hue=0.05, p=0.8),
        ], bbox_params=bbox_params),

        # 6: Scale + rotation (hand closer/farther)
        A.Compose([
            A.RandomScale(scale_limit=0.2, p=1.0),
            A.Rotate(limit=10, p=0.6),
            A.PadIfNeeded(min_height=480, min_width=640, border_mode=cv2.BORDER_REFLECT_101),
        ], bbox_params=bbox_params),

        # 7: Motion blur + brightness (hand moving)
        A.Compose([
            A.MotionBlur(blur_limit=7, p=1.0),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.2, p=0.6),
        ], bbox_params=bbox_params),

        # 8: CoarseDropout + color (partial occlusion)
        A.Compose([
            A.CoarseDropout(max_holes=6, max_height=40, max_width=40, fill=0, p=1.0),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.5),
        ], bbox_params=bbox_params),
    ]

    return pipelines


def augment_split(split_name, copies=None):
    """Augment all images in a dataset split (train/val)."""
    if copies is None:
        copies = AUGMENT_COPIES
    split_dir = os.path.join(DATASET_DIR, split_name)
    images_dir = os.path.join(split_dir, "images")
    annotations_dir = os.path.join(split_dir, "annotations")

    if not os.path.exists(images_dir):
        print(f"Skipping {split_name} - no images directory found")
        return 0

    image_files = sorted(
        glob.glob(os.path.join(images_dir, "*.jpg")) +
        glob.glob(os.path.join(images_dir, "*.png")) +
        glob.glob(os.path.join(images_dir, "*.jpeg"))
    )

    # Only augment original images (skip previously augmented ones)
    original_files = [f for f in image_files if "_aug" not in os.path.basename(f)]
    print(f"\n{split_name}: {len(original_files)} original images, generating {copies} copies each")

    pipelines = get_augmentation_pipelines()
    total_generated = 0

    for img_path in tqdm(original_files, desc=f"Augmenting {split_name}"):
        filename = os.path.basename(img_path)
        name_base = os.path.splitext(filename)[0]

        # Load image
        image = cv2.imread(img_path)
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load annotation
        xml_path = os.path.join(annotations_dir, name_base + ".xml")
        if os.path.exists(xml_path):
            boxes, labels, _ = parse_voc_xml(xml_path)
        else:
            # Fallback: use filename for label, full image for box
            h, w = image.shape[:2]
            label_str = filename.split("_")[0].upper()
            boxes = [[w * 0.2, h * 0.1, w * 0.8, h * 0.9]]
            labels = [label_str]

        if len(boxes) == 0:
            continue

        # Generate augmented copies
        for i in range(copies):
            pipeline = pipelines[i % len(pipelines)]

            try:
                transformed = pipeline(
                    image=image,
                    bboxes=boxes,
                    labels=labels,
                )
            except Exception:
                continue

            aug_image = transformed['image']
            aug_boxes = transformed['bboxes']
            aug_labels = transformed['labels']

            if len(aug_boxes) == 0:
                continue

            # Save augmented image
            aug_filename = f"{name_base}_aug{i+1}.jpg"
            aug_img_path = os.path.join(images_dir, aug_filename)
            aug_image_bgr = cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(aug_img_path, aug_image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

            # Save augmented annotation
            aug_xml_name = f"{name_base}_aug{i+1}.xml"
            aug_xml_path = os.path.join(annotations_dir, aug_xml_name)
            xml_tree = create_voc_xml(aug_filename, aug_image.shape, aug_boxes, aug_labels)
            tree = ET.ElementTree(xml_tree)
            ET.indent(tree, space="  ")
            tree.write(aug_xml_path, encoding="unicode")

            total_generated += 1

    return total_generated


def main():
    print("=" * 60)
    print("DATASET AUGMENTATION")
    print("=" * 60)
    print(f"Copies per image: {AUGMENT_COPIES}")
    print(f"Dataset dir: {DATASET_DIR}")

    total = 0

    # Augment training set (most important)
    total += augment_split("train", copies=AUGMENT_COPIES)

    # Augment validation set with fewer copies
    total += augment_split("val", copies=3)

    # Count final dataset size
    print("\n" + "=" * 60)
    print("AUGMENTATION COMPLETE")
    print("=" * 60)
    print(f"Total augmented images generated: {total}")

    for split in ["train", "val"]:
        img_dir = os.path.join(DATASET_DIR, split, "images")
        if os.path.exists(img_dir):
            count = len(glob.glob(os.path.join(img_dir, "*.jpg")) +
                       glob.glob(os.path.join(img_dir, "*.png")))
            print(f"  {split}: {count} total images")

    print("\nDataset is ready for training!")
    print("Next step: python train_gpu.py (on RTX 4050)")


if __name__ == "__main__":
    main()
