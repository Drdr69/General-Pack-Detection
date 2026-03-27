import os
import cv2
import yaml
import numpy as np
from PIL import Image
import torch
from transformers import pipeline
import glob

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def run_auto_labeling(config):
    raw_dir = config["data"]["raw_dir"]
    dataset_dir = config["data"]["dataset_dir"]
    prompt = config["labeling"].get("prompt", "a pack of pampers")
    threshold = config["labeling"].get("confidence_threshold", 0.1)

    os.makedirs(os.path.join(dataset_dir, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(dataset_dir, "labels", "train"), exist_ok=True)
    os.makedirs(os.path.join(dataset_dir, "images", "val"), exist_ok=True)
    os.makedirs(os.path.join(dataset_dir, "labels", "val"), exist_ok=True)

    print("Initializing zero-shot object detector...")
    # Load OWL-ViT model for zero-shot object detection
    detector = pipeline(model="google/owlvit-base-patch32", task="zero-shot-object-detection")

    image_files = glob.glob(os.path.join(raw_dir, "*.[jp][pn][gG]*")) # .jpg, .jpeg, .png
    if not image_files:
        print(f"No images found in {raw_dir}.")
        return

    print(f"Found {len(image_files)} images. Starting auto-labeling process...")

    # We will split data into train/val (80/20)
    num_val = max(1, int(len(image_files) * 0.2))
    val_indices = set(np.random.choice(len(image_files), num_val, replace=False))

    for i, img_path in enumerate(image_files):
        img_name = os.path.basename(img_path)
        base_name, _ = os.path.splitext(img_name)

        split = "val" if i in val_indices else "train"

        try:
            pil_image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            continue

        img_width, img_height = pil_image.size
        cv_img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        # Detect the pampers packs
        predictions = detector(
            pil_image,
            candidate_labels=[prompt],
        )

        # Filter predictions by confidence threshold
        predictions = [p for p in predictions if p["score"] > threshold]

        if not predictions:
            print(f"No predictions found for {img_name}")
            continue

        # We need the pack closest to the camera.
        # Typically, closest objects are lower in the image, meaning they have a higher y_max value.
        best_pred = None
        max_y = -1
        for pred in predictions:
            box = pred["box"]
            y_max = box["ymax"]
            if y_max > max_y:
                max_y = y_max
                best_pred = pred

        if not best_pred:
            continue

        box = best_pred["box"]
        x_min, y_min, x_max, y_max = int(box["xmin"]), int(box["ymin"]), int(box["xmax"]), int(box["ymax"])

        # Expand the box slightly for GrabCut
        expand = 10
        x_min = max(0, x_min - expand)
        y_min = max(0, y_min - expand)
        x_max = min(img_width, x_max + expand)
        y_max = min(img_height, y_max + expand)

        # Use GrabCut to find the exact mask
        mask = np.zeros(cv_img.shape[:2], np.uint8)
        bgdModel = np.zeros((1,65), np.float64)
        fgdModel = np.zeros((1,65), np.float64)
        rect = (x_min, y_min, x_max - x_min, y_max - y_min)

        try:
            cv2.grabCut(cv_img, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
        except Exception as e:
            print(f"GrabCut failed for {img_name}: {e}")
            continue

        mask2 = np.where((mask==2)|(mask==0), 0, 1).astype('uint8')

        # Find contours
        contours, _ = cv2.findContours(mask2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            print(f"No contour found after GrabCut for {img_name}")
            continue

        # Keep the largest contour
        largest_contour = max(contours, key=cv2.contourArea)

        if cv2.contourArea(largest_contour) < 100:
            print(f"Contour too small for {img_name}")
            continue

        # Convert contour to YOLO segmentation format: class_id x1 y1 x2 y2 ... (normalized)
        normalized_points = []
        for point in largest_contour:
            x, y = point[0]
            normalized_points.append(f"{x / img_width:.6f} {y / img_height:.6f}")

        # Class ID is 0
        yolo_seg_line = f"0 {' '.join(normalized_points)}"

        # Save image and label
        dest_img_path = os.path.join(dataset_dir, "images", split, img_name)
        dest_label_path = os.path.join(dataset_dir, "labels", split, f"{base_name}.txt")

        pil_image.save(dest_img_path)
        with open(dest_label_path, "w") as f:
            f.write(yolo_seg_line + "\n")

    print(f"Auto-labeling complete. Data saved in {dataset_dir}")

    # Generate YOLO dataset YAML
    dataset_yaml_path = os.path.join(dataset_dir, "dataset.yaml")
    with open(dataset_yaml_path, "w") as f:
        f.write(f"path: {os.path.abspath(dataset_dir)}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("nc: 1\n")
        f.write("names:\n")
        f.write("  0: pampers_pack\n")

    print(f"Dataset YAML saved to {dataset_yaml_path}")

if __name__ == "__main__":
    config = load_config()
    run_auto_labeling(config)
