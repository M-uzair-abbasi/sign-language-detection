"""
Simple Annotation Tool for Sign Language Dataset.
Creates bounding box annotations in Pascal VOC XML format.
This script provides a GUI-based annotation tool using OpenCV.
"""

import cv2
import os
import glob
import xml.etree.ElementTree as ET
from xml.dom import minidom


# Configuration
DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
ANNOTATIONS_DIR = os.path.join(DATASET_DIR, "annotations")

# Global variables for mouse callback
drawing = False
ix, iy = -1, -1
fx, fy = -1, -1
current_box = None
boxes = []


def mouse_callback(event, x, y, flags, param):
    """Handle mouse events for drawing bounding boxes."""
    global drawing, ix, iy, fx, fy, current_box

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            fx, fy = x, y
            current_box = (min(ix, fx), min(iy, fy), max(ix, fx), max(iy, fy))
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        fx, fy = x, y
        current_box = (min(ix, fx), min(iy, fy), max(ix, fx), max(iy, fy))
        if abs(fx - ix) > 5 and abs(fy - iy) > 5:
            boxes.append(current_box)
        current_box = None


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


def annotate_images():
    """Main annotation loop."""
    global boxes, current_box

    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)

    image_files = sorted(glob.glob(os.path.join(IMAGES_DIR, "*.jpg")) +
                         glob.glob(os.path.join(IMAGES_DIR, "*.png")) +
                         glob.glob(os.path.join(IMAGES_DIR, "*.jpeg")))

    if not image_files:
        print("No images found in", IMAGES_DIR)
        print("Please run collect_dataset.py first or place images manually.")
        return

    print("=" * 60)
    print("SIGN LANGUAGE ANNOTATION TOOL")
    print("=" * 60)
    print(f"Found {len(image_files)} images to annotate")
    print("\nInstructions:")
    print("- Draw bounding box around the hand sign")
    print("- Press 'n' to save and go to next image")
    print("- Press 'r' to reset boxes for current image")
    print("- Press 'q' to quit")
    print("=" * 60)

    cv2.namedWindow("Annotation Tool")
    cv2.setMouseCallback("Annotation Tool", mouse_callback)

    for idx, image_path in enumerate(image_files):
        boxes = []
        current_box = None
        img = cv2.imread(image_path)
        if img is None:
            continue

        filename = os.path.basename(image_path)
        # Extract label from filename (e.g., A_01.jpg -> A)
        label = filename.split("_")[0].upper()

        print(f"\nAnnotating [{idx + 1}/{len(image_files)}]: {filename} (Label: {label})")

        while True:
            display = img.copy()

            # Draw existing boxes
            for box in boxes:
                cv2.rectangle(display, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
                cv2.putText(display, label, (box[0], box[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Draw current box being drawn
            if current_box:
                cv2.rectangle(display, (current_box[0], current_box[1]),
                              (current_box[2], current_box[3]), (0, 0, 255), 2)

            # Display info
            cv2.putText(display, f"Image: {filename} | Label: {label} | Boxes: {len(boxes)}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.putText(display, "n:save&next | r:reset | q:quit",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            cv2.imshow("Annotation Tool", display)
            key = cv2.waitKey(20) & 0xFF

            if key == ord('n'):
                if boxes:
                    labels_list = [label] * len(boxes)
                    xml_str = create_voc_xml(image_path, img.shape, boxes, labels_list)
                    xml_filename = os.path.splitext(filename)[0] + ".xml"
                    xml_path = os.path.join(ANNOTATIONS_DIR, xml_filename)
                    with open(xml_path, 'w') as f:
                        f.write(xml_str)
                    print(f"  Saved annotation: {xml_filename} ({len(boxes)} boxes)")
                else:
                    print(f"  No boxes drawn, skipping {filename}")
                break
            elif key == ord('r'):
                boxes = []
                print("  Reset boxes")
            elif key == ord('q'):
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()
    print("\nAnnotation complete!")


def generate_sample_annotations():
    """
    Generate sample annotations for existing images.
    Used when GUI is not available (headless mode).
    Places a bounding box in the center of each image.
    """
    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)

    image_files = sorted(glob.glob(os.path.join(IMAGES_DIR, "*.jpg")) +
                         glob.glob(os.path.join(IMAGES_DIR, "*.png")) +
                         glob.glob(os.path.join(IMAGES_DIR, "*.jpeg")))

    if not image_files:
        print("No images found. Creating synthetic dataset...")
        create_synthetic_dataset()
        image_files = sorted(glob.glob(os.path.join(IMAGES_DIR, "*.jpg")))

    for image_path in image_files:
        img = cv2.imread(image_path)
        if img is None:
            continue

        h, w = img.shape[:2]
        filename = os.path.basename(image_path)
        label = filename.split("_")[0].upper()

        # Place bounding box in center region
        x1 = int(w * 0.2)
        y1 = int(h * 0.15)
        x2 = int(w * 0.8)
        y2 = int(h * 0.85)

        bbox = [(x1, y1, x2, y2)]
        labels = [label]

        xml_str = create_voc_xml(image_path, img.shape, bbox, labels)
        xml_filename = os.path.splitext(filename)[0] + ".xml"
        xml_path = os.path.join(ANNOTATIONS_DIR, xml_filename)
        with open(xml_path, 'w') as f:
            f.write(xml_str)

    print(f"Generated annotations for {len(image_files)} images in {ANNOTATIONS_DIR}")


def create_synthetic_dataset():
    """Create a synthetic dataset with hand-like shapes for testing."""
    import numpy as np
    import string

    os.makedirs(IMAGES_DIR, exist_ok=True)
    classes = list(string.ascii_uppercase)

    print("Creating synthetic sign language dataset...")
    np.random.seed(42)

    for cls in classes:
        for i in range(1, IMAGES_PER_CLASS := 10 + 1):
            # Create random background
            bg_color = np.random.randint(50, 200, 3).tolist()
            img = np.full((480, 640, 3), bg_color, dtype=np.uint8)

            # Add some noise/texture to background
            noise = np.random.randint(-30, 30, img.shape, dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            # Draw a hand-like shape (circle for palm + rectangles for fingers)
            cx, cy = 320 + np.random.randint(-80, 80), 240 + np.random.randint(-60, 60)
            palm_radius = np.random.randint(50, 80)
            skin_color = (
                np.random.randint(170, 230),
                np.random.randint(120, 180),
                np.random.randint(100, 160)
            )

            # Draw palm
            cv2.circle(img, (cx, cy), palm_radius, skin_color, -1)

            # Draw fingers based on letter
            letter_idx = ord(cls) - ord('A')
            num_fingers = (letter_idx % 5) + 1
            for f in range(num_fingers):
                angle = -90 + (f - num_fingers // 2) * 25
                import math
                rad = math.radians(angle)
                finger_len = np.random.randint(60, 100)
                finger_w = np.random.randint(10, 18)
                fx_pos = int(cx + palm_radius * math.cos(rad))
                fy_pos = int(cy + palm_radius * math.sin(rad))
                ex = int(fx_pos + finger_len * math.cos(rad))
                ey = int(fy_pos + finger_len * math.sin(rad))
                cv2.line(img, (fx_pos, fy_pos), (ex, ey), skin_color, finger_w)

            # Draw letter on the hand for reference (small, semi-transparent)
            cv2.putText(img, cls, (cx - 15, cy + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

            filename = f"{cls}_{i:02d}.jpg"
            cv2.imwrite(os.path.join(IMAGES_DIR, filename), img)

    total = len(classes) * 10
    print(f"Created {total} synthetic images in {IMAGES_DIR}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--auto":
        # Auto mode: create synthetic dataset and generate annotations
        create_synthetic_dataset()
        generate_sample_annotations()
    else:
        annotate_images()
