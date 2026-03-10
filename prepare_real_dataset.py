"""
Prepare the real sign language dataset for training.
- Flattens class-folder structure (A/, B/, ...) into flat naming (A_01.jpg, ...)
- Auto-generates Pascal VOC XML annotations (bounding box around the hand)
- Splits into train/val/test (70/15/15) with stratified sampling
"""

import os
import sys
import glob
import shutil
import random
import string
import cv2
import numpy as np
import xml.etree.ElementTree as ET
from xml.dom import minidom
from collections import defaultdict

# ── Config ──────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR     = os.path.join(BASE_DIR, "dataset")
RAW_IMAGES_DIR  = os.path.join(DATASET_DIR, "images")      # class-folder structure
FLAT_DIR        = os.path.join(DATASET_DIR, "images_flat")  # flattened A_01.jpg style
ANNOTATIONS_DIR = os.path.join(DATASET_DIR, "annotations")
TRAIN_DIR       = os.path.join(DATASET_DIR, "train")
VAL_DIR         = os.path.join(DATASET_DIR, "val")
TEST_DIR        = os.path.join(DATASET_DIR, "test")

CLASSES     = list(string.ascii_uppercase)
SEED        = 42
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15


def create_voc_xml(filename, img_shape, bbox, label):
    """Create Pascal VOC XML annotation string."""
    h, w, c = img_shape
    ann = ET.Element("annotation")
    ET.SubElement(ann, "folder").text   = "images"
    ET.SubElement(ann, "filename").text = filename
    sz = ET.SubElement(ann, "size")
    ET.SubElement(sz, "width").text  = str(w)
    ET.SubElement(sz, "height").text = str(h)
    ET.SubElement(sz, "depth").text  = str(c)
    ET.SubElement(ann, "segmented").text = "0"

    obj = ET.SubElement(ann, "object")
    ET.SubElement(obj, "name").text      = label
    ET.SubElement(obj, "pose").text      = "Unspecified"
    ET.SubElement(obj, "truncated").text = "0"
    ET.SubElement(obj, "difficult").text = "0"
    bb = ET.SubElement(obj, "bndbox")
    ET.SubElement(bb, "xmin").text = str(int(bbox[0]))
    ET.SubElement(bb, "ymin").text = str(int(bbox[1]))
    ET.SubElement(bb, "xmax").text = str(int(bbox[2]))
    ET.SubElement(bb, "ymax").text = str(int(bbox[3]))

    return minidom.parseString(ET.tostring(ann)).toprettyxml(indent="  ")


def compute_hand_bbox(img):
    """
    Compute a tight bounding box around the hand region.
    Uses skin-color detection + contour finding, with fallback to image edges.
    """
    h, w = img.shape[:2]

    # Convert to HSV for skin detection
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Skin colour range (works for most skin tones in the images)
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([25, 255, 255], dtype=np.uint8)
    mask1 = cv2.inRange(hsv, lower_skin, upper_skin)
    # Second range for reddish skin
    lower2 = np.array([160, 20, 70], dtype=np.uint8)
    upper2 = np.array([180, 255, 255], dtype=np.uint8)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask = mask1 | mask2

    # Also detect the red landmark dots (they are part of the hand region)
    lower_red1 = np.array([0, 100, 100], dtype=np.uint8)
    upper_red1 = np.array([10, 255, 255], dtype=np.uint8)
    lower_red2 = np.array([160, 100, 100], dtype=np.uint8)
    upper_red2 = np.array([180, 255, 255], dtype=np.uint8)
    red_mask = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)
    mask = mask | red_mask

    # Clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # Merge all significant contours
        all_points = []
        for cnt in contours:
            if cv2.contourArea(cnt) > 100:
                all_points.append(cnt)
        if all_points:
            merged = np.vstack(all_points)
            x, y, bw, bh = cv2.boundingRect(merged)
            # Add small padding
            pad = 10
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + bw + pad)
            y2 = min(h, y + bh + pad)
            # Only use if bbox covers a reasonable area
            if bw * bh > 0.05 * w * h:
                return (x1, y1, x2, y2)

    # Fallback: use most of the image (since these are already cropped hand images)
    pad_pct = 0.05
    return (int(w * pad_pct), int(h * pad_pct),
            int(w * (1 - pad_pct)), int(h * (1 - pad_pct)))


def step1_flatten_images():
    """Flatten class-folder structure into flat files: A_01.jpg, A_02.jpg, ..."""
    os.makedirs(FLAT_DIR, exist_ok=True)

    total = 0
    for cls in CLASSES:
        cls_dir = os.path.join(RAW_IMAGES_DIR, cls)
        if not os.path.isdir(cls_dir):
            print(f"  Warning: no folder for class {cls}")
            continue

        imgs = sorted(
            glob.glob(os.path.join(cls_dir, "*.jpg")) +
            glob.glob(os.path.join(cls_dir, "*.png")) +
            glob.glob(os.path.join(cls_dir, "*.jpeg"))
        )

        for i, src in enumerate(imgs, 1):
            dst_name = f"{cls}_{i:02d}.jpg"
            dst_path = os.path.join(FLAT_DIR, dst_name)
            # Read and re-save to ensure consistent format
            img = cv2.imread(src)
            if img is not None:
                cv2.imwrite(dst_path, img)
                total += 1

    print(f"Flattened {total} images into {FLAT_DIR}")
    return total


def step2_generate_annotations():
    """Generate Pascal VOC XML annotations for each flattened image."""
    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)

    image_files = sorted(glob.glob(os.path.join(FLAT_DIR, "*.jpg")))
    print(f"Generating annotations for {len(image_files)} images...")

    for img_path in image_files:
        img = cv2.imread(img_path)
        if img is None:
            continue

        fn    = os.path.basename(img_path)
        label = fn.split("_")[0].upper()
        bbox  = compute_hand_bbox(img)

        xml_str = create_voc_xml(fn, img.shape, bbox, label)
        xml_fn  = os.path.splitext(fn)[0] + ".xml"
        with open(os.path.join(ANNOTATIONS_DIR, xml_fn), "w") as f:
            f.write(xml_str)

    print(f"Generated {len(image_files)} annotations in {ANNOTATIONS_DIR}")


def step3_split_dataset():
    """Stratified split into train/val/test."""
    for split_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        os.makedirs(os.path.join(split_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(split_dir, "annotations"), exist_ok=True)

    random.seed(SEED)

    all_images = sorted(glob.glob(os.path.join(FLAT_DIR, "*.jpg")))
    class_images = defaultdict(list)
    for p in all_images:
        cls = os.path.basename(p).split("_")[0].upper()
        class_images[cls].append(p)

    counts = {"train": 0, "val": 0, "test": 0}

    for cls, imgs in sorted(class_images.items()):
        random.shuffle(imgs)
        n       = len(imgs)
        n_train = max(1, int(n * TRAIN_RATIO))
        n_val   = max(1, int(n * VAL_RATIO))

        splits = {
            "train": imgs[:n_train],
            "val":   imgs[n_train:n_train + n_val],
            "test":  imgs[n_train + n_val:],
        }

        # Ensure at least 1 test image
        if not splits["test"] and len(splits["val"]) > 1:
            splits["test"] = [splits["val"].pop()]
        elif not splits["test"] and len(splits["train"]) > 1:
            splits["test"] = [splits["train"].pop()]

        dest_map = {TRAIN_DIR: splits["train"],
                    VAL_DIR:   splits["val"],
                    TEST_DIR:  splits["test"]}

        for dest, paths in dest_map.items():
            for p in paths:
                fn  = os.path.basename(p)
                xml = os.path.splitext(fn)[0] + ".xml"
                shutil.copy2(p, os.path.join(dest, "images", fn))
                xml_src = os.path.join(ANNOTATIONS_DIR, xml)
                if os.path.exists(xml_src):
                    shutil.copy2(xml_src, os.path.join(dest, "annotations", xml))

        counts["train"] += len(splits["train"])
        counts["val"]   += len(splits["val"])
        counts["test"]  += len(splits["test"])

    print(f"\nSplit complete:")
    print(f"  Train : {counts['train']} images")
    print(f"  Val   : {counts['val']} images")
    print(f"  Test  : {counts['test']} images")


def main():
    print("=" * 60)
    print("PREPARING REAL SIGN LANGUAGE DATASET")
    print("=" * 60)

    print("\n[Step 1] Flattening class folders...")
    step1_flatten_images()

    print("\n[Step 2] Generating bounding box annotations...")
    step2_generate_annotations()

    print("\n[Step 3] Splitting into train/val/test...")
    step3_split_dataset()

    print("\n" + "=" * 60)
    print("DATASET READY FOR TRAINING")
    print("=" * 60)


if __name__ == "__main__":
    main()
