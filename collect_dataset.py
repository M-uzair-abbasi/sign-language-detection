"""
Dataset Collection Script for Sign Language Detection
Captures images from webcam for each alphabet class (A-Z).
10 images per class with different backgrounds/poses.
"""

import cv2
import os
import time
import string

# Configuration
DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "images")
IMAGES_PER_CLASS = 10
CLASSES = list(string.ascii_uppercase)  # A-Z


def collect_images():
    """Capture images from webcam for each alphabet class."""
    os.makedirs(DATASET_DIR, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        print("If running headless, please manually place images in dataset/images/")
        print("Naming convention: A_01.jpg, A_02.jpg, ..., Z_10.jpg")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("=" * 60)
    print("SIGN LANGUAGE DATASET COLLECTION")
    print("=" * 60)
    print(f"Classes: {', '.join(CLASSES)}")
    print(f"Images per class: {IMAGES_PER_CLASS}")
    print(f"Total images to capture: {len(CLASSES) * IMAGES_PER_CLASS}")
    print("=" * 60)
    print("\nInstructions:")
    print("- Press 'c' to capture an image")
    print("- Press 's' to skip to the next class")
    print("- Press 'q' to quit")
    print("- Try different backgrounds and hand positions\n")

    for cls in CLASSES:
        cls_dir = DATASET_DIR
        os.makedirs(cls_dir, exist_ok=True)

        count = 0
        print(f"\n--- Now collecting for letter: {cls} ---")
        print(f"Show the sign for '{cls}' and press 'c' to capture")

        while count < IMAGES_PER_CLASS:
            ret, frame = cap.read()
            if not ret:
                print("Error reading from webcam")
                break

            # Display info on frame
            display = frame.copy()
            cv2.putText(display, f"Letter: {cls} | Captured: {count}/{IMAGES_PER_CLASS}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(display, "Press 'c' to capture, 's' to skip, 'q' to quit",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            # Draw ROI rectangle
            h, w = frame.shape[:2]
            roi_x1, roi_y1 = w // 4, h // 6
            roi_x2, roi_y2 = 3 * w // 4, 5 * h // 6
            cv2.rectangle(display, (roi_x1, roi_y1), (roi_x2, roi_y2), (0, 255, 0), 2)
            cv2.putText(display, "Place hand here", (roi_x1 + 10, roi_y1 + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.imshow("Sign Language Dataset Collection", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('c'):
                count += 1
                filename = f"{cls}_{count:02d}.jpg"
                filepath = os.path.join(cls_dir, filename)
                cv2.imwrite(filepath, frame)
                print(f"  Saved: {filename}")
                time.sleep(0.3)
            elif key == ord('s'):
                print(f"  Skipped letter {cls}")
                break
            elif key == ord('q'):
                print("Quitting...")
                cap.release()
                cv2.destroyAllWindows()
                return

    cap.release()
    cv2.destroyAllWindows()
    print("\n" + "=" * 60)
    print("Dataset collection complete!")
    print(f"Images saved in: {DATASET_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    collect_images()
