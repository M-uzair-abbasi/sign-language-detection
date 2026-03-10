"""
Dataset Preparation Script for Sign Language Detection.
Downloads ASL dataset from Kaggle or creates synthetic data,
then organizes into train/val/test splits with Pascal VOC annotations.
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
from pathlib import Path

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
ANNOTATIONS_DIR = os.path.join(DATASET_DIR, "annotations")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")
TEST_DIR = os.path.join(DATASET_DIR, "test")

CLASSES = list(string.ascii_uppercase)  # A-Z
IMAGES_PER_CLASS = 10
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42


def create_voc_xml(image_path, img_shape, bboxes, labels):
    """Create Pascal VOC format XML annotation."""
    h, w, c = img_shape
    filename = os.path.basename(image_path)

    annotation = ET.Element("annotation")
    ET.SubElement(annotation, "folder").text = "images"
    ET.SubElement(annotation, "filename").text = filename

    size = ET.SubElement(annotation, "size")
    ET.SubElement(size, "width").text = str(w)
    ET.SubElement(size, "height").text = str(h)
    ET.SubElement(size, "depth").text = str(c)

    ET.SubElement(annotation, "segmented").text = "0"

    for bbox, label in zip(bboxes, labels):
        obj = ET.SubElement(annotation, "object")
        ET.SubElement(obj, "name").text = label
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"

        bndbox = ET.SubElement(obj, "bndbox")
        ET.SubElement(bndbox, "xmin").text = str(int(bbox[0]))
        ET.SubElement(bndbox, "ymin").text = str(int(bbox[1]))
        ET.SubElement(bndbox, "xmax").text = str(int(bbox[2]))
        ET.SubElement(bndbox, "ymax").text = str(int(bbox[3]))

    xml_str = minidom.parseString(ET.tostring(annotation)).toprettyxml(indent="  ")
    return xml_str


def try_download_kaggle_dataset():
    """
    Try to download ASL Alphabet dataset from Kaggle.
    Requires: pip install kaggle, and ~/.kaggle/kaggle.json configured.
    Dataset: https://www.kaggle.com/datasets/grassknoted/asl-alphabet
    """
    try:
        import kaggle
        print("Downloading ASL Alphabet dataset from Kaggle...")
        kaggle.api.dataset_download_files(
            'grassknoted/asl-alphabet',
            path=os.path.join(DATASET_DIR, "kaggle_raw"),
            unzip=True
        )
        return True
    except Exception as e:
        print(f"Kaggle download failed: {e}")
        print("Falling back to synthetic dataset generation...")
        return False


def process_kaggle_dataset():
    """Process downloaded Kaggle ASL dataset into our format."""
    kaggle_dir = os.path.join(DATASET_DIR, "kaggle_raw", "asl_alphabet_train", "asl_alphabet_train")

    if not os.path.exists(kaggle_dir):
        # Try alternative path structure
        kaggle_dir = os.path.join(DATASET_DIR, "kaggle_raw", "asl_alphabet_train")

    if not os.path.exists(kaggle_dir):
        print(f"Kaggle dataset not found at expected path: {kaggle_dir}")
        return False

    os.makedirs(IMAGES_DIR, exist_ok=True)
    print("Processing Kaggle dataset...")

    for cls in CLASSES:
        cls_dir = os.path.join(kaggle_dir, cls)
        if not os.path.exists(cls_dir):
            print(f"  Warning: Class {cls} not found in Kaggle dataset")
            continue

        images = sorted(glob.glob(os.path.join(cls_dir, "*.jpg")) +
                        glob.glob(os.path.join(cls_dir, "*.png")))

        # Take IMAGES_PER_CLASS random images
        random.seed(RANDOM_SEED)
        selected = random.sample(images, min(IMAGES_PER_CLASS, len(images)))

        for i, img_path in enumerate(selected, 1):
            dst = os.path.join(IMAGES_DIR, f"{cls}_{i:02d}.jpg")
            img = cv2.imread(img_path)
            if img is not None:
                # Resize to standard size
                img = cv2.resize(img, (640, 480))
                cv2.imwrite(dst, img)

    print(f"Processed Kaggle images into {IMAGES_DIR}")
    return True


def create_synthetic_dataset():
    """Create a synthetic dataset with hand-like shapes for each letter."""
    import math

    os.makedirs(IMAGES_DIR, exist_ok=True)
    np.random.seed(RANDOM_SEED)

    print("Creating synthetic sign language dataset...")

    for cls in CLASSES:
        for i in range(1, IMAGES_PER_CLASS + 1):
            # Create random background
            bg_color = np.random.randint(50, 200, 3).tolist()
            img = np.full((480, 640, 3), bg_color, dtype=np.uint8)

            # Add noise/texture to background
            noise = np.random.randint(-30, 30, img.shape, dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            # Add some background objects for realism
            for _ in range(np.random.randint(2, 6)):
                rx, ry = np.random.randint(0, 640), np.random.randint(0, 480)
                rw, rh = np.random.randint(20, 100), np.random.randint(20, 100)
                rc = tuple(np.random.randint(0, 255, 3).tolist())
                cv2.rectangle(img, (rx, ry), (rx + rw, ry + rh), rc, -1)

            # Draw a hand-like shape
            cx = 320 + np.random.randint(-80, 80)
            cy = 240 + np.random.randint(-60, 60)
            palm_radius = np.random.randint(50, 80)

            # Skin color variation
            skin_colors = [
                (np.random.randint(170, 230), np.random.randint(120, 180), np.random.randint(100, 160)),
                (np.random.randint(130, 190), np.random.randint(90, 140), np.random.randint(70, 120)),
                (np.random.randint(200, 245), np.random.randint(170, 210), np.random.randint(140, 190)),
            ]
            skin_color = skin_colors[np.random.randint(0, len(skin_colors))]

            # Draw palm
            cv2.ellipse(img, (cx, cy), (palm_radius, int(palm_radius * 1.2)),
                        np.random.randint(-15, 15), 0, 360, skin_color, -1)

            # Draw fingers based on letter index for variation
            letter_idx = ord(cls) - ord('A')
            num_fingers = (letter_idx % 5) + 1
            finger_configs = []

            for f in range(num_fingers):
                angle = -90 + (f - num_fingers // 2) * (20 + np.random.randint(-5, 5))
                rad = math.radians(angle)
                finger_len = np.random.randint(60, 110)
                finger_w = np.random.randint(12, 20)
                fx_pos = int(cx + palm_radius * math.cos(rad))
                fy_pos = int(cy + palm_radius * math.sin(rad))
                ex = int(fx_pos + finger_len * math.cos(rad))
                ey = int(fy_pos + finger_len * math.sin(rad))
                cv2.line(img, (fx_pos, fy_pos), (ex, ey), skin_color, finger_w)
                # Round fingertip
                cv2.circle(img, (ex, ey), finger_w // 2, skin_color, -1)
                finger_configs.append((ex, ey))

            # Add thumb for some letters
            if letter_idx % 3 != 0:
                thumb_angle = math.radians(30 + np.random.randint(-10, 10))
                thumb_len = np.random.randint(40, 70)
                tx = int(cx + palm_radius * math.cos(thumb_angle))
                ty = int(cy + palm_radius * math.sin(thumb_angle))
                tex = int(tx + thumb_len * math.cos(thumb_angle))
                tey = int(ty + thumb_len * math.sin(thumb_angle))
                cv2.line(img, (tx, ty), (tex, tey), skin_color, np.random.randint(14, 22))

            # Draw letter subtly on the hand
            cv2.putText(img, cls, (cx - 15, cy + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        tuple(max(0, c - 40) for c in skin_color), 2)

            filename = f"{cls}_{i:02d}.jpg"
            cv2.imwrite(os.path.join(IMAGES_DIR, filename), img)

    total = len(CLASSES) * IMAGES_PER_CLASS
    print(f"Created {total} synthetic images in {IMAGES_DIR}")


def generate_annotations():
    """Generate bounding box annotations for all images."""
    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)

    image_files = sorted(glob.glob(os.path.join(IMAGES_DIR, "*.jpg")) +
                         glob.glob(os.path.join(IMAGES_DIR, "*.png")) +
                         glob.glob(os.path.join(IMAGES_DIR, "*.jpeg")))

    print(f"Generating annotations for {len(image_files)} images...")

    for image_path in image_files:
        img = cv2.imread(image_path)
        if img is None:
            continue

        h, w = img.shape[:2]
        filename = os.path.basename(image_path)
        label = filename.split("_")[0].upper()

        # Convert to grayscale and find the hand region using thresholding
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (11, 11), 0)

        # Use adaptive thresholding to find prominent objects
        # For synthetic images, place bbox around center region where hand is drawn
        x1 = int(w * 0.2)
        y1 = int(h * 0.1)
        x2 = int(w * 0.8)
        y2 = int(h * 0.9)

        # Try to tighten the bounding box using edge detection
        edges = cv2.Canny(blurred, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            # Find the largest contour in the center region
            best_contour = None
            best_area = 0
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > best_area and area > 500:
                    mx, my, mw, mh = cv2.boundingRect(cnt)
                    # Check if contour is roughly in center
                    if (w * 0.1 < mx < w * 0.7) and (h * 0.05 < my < h * 0.7):
                        best_area = area
                        best_contour = cnt

            if best_contour is not None:
                bx, by, bw, bh = cv2.boundingRect(best_contour)
                # Add padding
                pad = 40
                x1 = max(0, bx - pad)
                y1 = max(0, by - pad)
                x2 = min(w, bx + bw + pad)
                y2 = min(h, by + bh + pad)

        bbox = [(x1, y1, x2, y2)]
        labels = [label]

        xml_str = create_voc_xml(image_path, img.shape, bbox, labels)
        xml_filename = os.path.splitext(filename)[0] + ".xml"
        xml_path = os.path.join(ANNOTATIONS_DIR, xml_filename)
        with open(xml_path, 'w') as f:
            f.write(xml_str)

    print(f"Generated {len(image_files)} annotations in {ANNOTATIONS_DIR}")


def split_dataset():
    """Split dataset into train/val/test sets."""
    for split_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        os.makedirs(os.path.join(split_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(split_dir, "annotations"), exist_ok=True)

    random.seed(RANDOM_SEED)

    # Group images by class
    all_images = sorted(glob.glob(os.path.join(IMAGES_DIR, "*.jpg")) +
                        glob.glob(os.path.join(IMAGES_DIR, "*.png")))

    class_images = {}
    for img_path in all_images:
        filename = os.path.basename(img_path)
        cls = filename.split("_")[0].upper()
        if cls not in class_images:
            class_images[cls] = []
        class_images[cls].append(img_path)

    train_count, val_count, test_count = 0, 0, 0

    for cls, images in sorted(class_images.items()):
        random.shuffle(images)
        n = len(images)
        n_train = max(1, int(n * TRAIN_RATIO))
        n_val = max(1, int(n * VAL_RATIO))

        train_imgs = images[:n_train]
        val_imgs = images[n_train:n_train + n_val]
        test_imgs = images[n_train + n_val:]

        # Ensure at least 1 test image
        if not test_imgs and len(val_imgs) > 1:
            test_imgs = [val_imgs.pop()]
        elif not test_imgs and len(train_imgs) > 1:
            test_imgs = [train_imgs.pop()]

        for img_path, split_dir in [(p, TRAIN_DIR) for p in train_imgs] + \
                                    [(p, VAL_DIR) for p in val_imgs] + \
                                    [(p, TEST_DIR) for p in test_imgs]:
            filename = os.path.basename(img_path)
            xml_filename = os.path.splitext(filename)[0] + ".xml"
            xml_path = os.path.join(ANNOTATIONS_DIR, xml_filename)

            shutil.copy2(img_path, os.path.join(split_dir, "images", filename))
            if os.path.exists(xml_path):
                shutil.copy2(xml_path, os.path.join(split_dir, "annotations", xml_filename))

        train_count += len(train_imgs)
        val_count += len(val_imgs)
        test_count += len(test_imgs)

    print(f"\nDataset split complete:")
    print(f"  Train: {train_count} images")
    print(f"  Val:   {val_count} images")
    print(f"  Test:  {test_count} images")


def main():
    print("=" * 60)
    print("SIGN LANGUAGE DATASET PREPARATION")
    print("=" * 60)

    # Step 1: Try Kaggle download, fall back to synthetic
    kaggle_success = False
    if "--kaggle" in sys.argv:
        kaggle_success = try_download_kaggle_dataset()
        if kaggle_success:
            kaggle_success = process_kaggle_dataset()

    if not kaggle_success:
        existing_images = glob.glob(os.path.join(IMAGES_DIR, "*.jpg")) + \
                          glob.glob(os.path.join(IMAGES_DIR, "*.png"))
        if existing_images:
            print(f"Found {len(existing_images)} existing images, using those.")
        else:
            create_synthetic_dataset()

    # Step 2: Generate annotations
    generate_annotations()

    # Step 3: Split into train/val/test
    split_dataset()

    print("\n" + "=" * 60)
    print("Dataset preparation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
