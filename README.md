# Automated Measurement of Pampers Packs on a Conveyor Belt

This project automates the measurement of the height and width of children's "pants bags" (pampers packs) on a conveyor belt. It provides an end-to-end pipeline that handles downloading the dataset, automatically labeling images using zero-shot object detection (OWL-ViT) combined with OpenCV GrabCut, training a YOLOv8 segmentation model, and finally deploying a Streamlit application for accurate dimensional measurement.

## Key Features

- **Automated Labeling**: Zero-shot detection to find pampers packs in images automatically. No manual labeling is required!
- **Closest Object Detection**: Focuses specifically on the pack that is closest to the camera (the one at the bottom of the image frame) even when multiple packs are visible in the image.
- **Accurate Measurement**: Uses an instance segmentation model (YOLOv8-Seg) to outline the exact contour of the pack and bounding box dimensions.
- **End-to-End Orchestration**: A single command runs the entire sequence: Download -> Label -> Train.
- **Streamlit Interface**: An intuitive UI to upload images, view the segmentation mask outline, and get instant height and width readings in millimeters.

## Prerequisites

1.  Python 3.8+
2.  Install required dependencies:

    ```bash
    pip install -r requirements.txt
    ```

## Setup & Configuration

Edit the `config.yaml` file to match your environment.

### 1. Data Source
- **Local Data**: Place your raw images in the `data/raw/` directory. Alternatively, set `local_path: "/path/to/your/images"` in `config.yaml` to copy them automatically.
- **Google Drive**: If you have a `.zip` file of images on Google Drive, set the `gdrive_link` parameter in `config.yaml`. The script will download and extract them to `data/raw/`.

### 2. Camera Calibration (CRITICAL)
For the pixel measurements to map correctly to real-world millimeters, you MUST calibrate the system.
- Determine how many millimeters a single pixel represents on the conveyor belt surface at the specific camera height.
- Update `mm_per_pixel: 1.0` in the `config.yaml` file under the `inference` section, or adjust it dynamically in the Streamlit app sidebar.

## Usage

### 1. Run the Full Pipeline

If you have 1000+ images and want to train/retrain the model from scratch, simply run the main orchestrator. This script operates sequentially without manual intervention.

```bash
python main.py
```

This script will:
1.  **Download/Copy Data**: Pulls images into `data/raw/`.
2.  **Auto-Label**: Uses a vision transformer to find the closest pampers pack in each image, segments it, and saves labels in YOLO format to `data/datasets/pants_bags/`.
3.  **Train**: Trains a YOLOv8-Seg model on the auto-labeled dataset and saves the best weights to `models/best.pt`.

### 2. Run the Interface (Inference)

Once the model is trained, start the Streamlit application to measure packs.

```bash
streamlit run app.py
```

- Navigate to the provided local URL (usually `http://localhost:8501`).
- Upload an image.
- The app will load the trained `models/best.pt`.
- It will outline the closest pack, draw a bounding box, and output its highly accurate height and width in mm.

## Troubleshooting

- **No objects found during auto-labeling**: The zero-shot detector might be missing the packs. Lower the `confidence_threshold` in `config.yaml` or try modifying the `prompt` (e.g., "a box of diapers", "packaging").
- **Measurements are wrong**: Double-check your `mm_per_pixel` calibration value. Even a small error here scales up significantly in the final measurement.
