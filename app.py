import streamlit as st
import cv2
import yaml
import numpy as np
from PIL import Image
from ultralytics import YOLO

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

# Initialize Streamlit config
config = load_config()
model_path = config["training"]["best_model_path"]
mm_per_pixel = config["inference"]["mm_per_pixel"]

st.set_page_config(page_title="Pampers Pack Dimension Measurement", layout="wide")

st.title("Pampers Pack Dimension Measurement System")
st.write("Upload an image of a pampers pack to measure its height and width accurately.")

# Add sidebar for calibration
st.sidebar.title("Calibration Settings")
mm_per_pixel = st.sidebar.number_input(
    "Millimeters per Pixel (Calibration Factor):",
    min_value=0.001,
    value=config["inference"]["mm_per_pixel"],
    format="%.3f"
)

st.sidebar.write("Ensure that this calibration factor matches the camera setup for the conveyor belt.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Load Image
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)

    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Load Model
    try:
        model = YOLO(model_path)
    except Exception as e:
        st.error(f"Failed to load model from {model_path}. Error: {e}")
        st.stop()

    st.write("Processing image...")

    # Inference
    results = model(img_array)

    if len(results) == 0 or results[0].masks is None:
        st.warning("No pampers pack detected in the image.")
    else:
        # Find the pack closest to the camera (max y_max)
        boxes = results[0].boxes
        masks = results[0].masks

        best_idx = -1
        max_y = -1
        for idx, box in enumerate(boxes):
            y_max = box.xyxy[0][3].item()
            if y_max > max_y:
                max_y = y_max
                best_idx = idx

        if best_idx == -1:
             st.warning("No pack found.")
        else:
            # YOLO already scales coordinates back to the original image in masks.xy and boxes.xyxy
            contour_coords = masks.xy[best_idx]  # List of [x, y] coordinates
            best_box = boxes[best_idx].xyxy[0].cpu().numpy() # [x1, y1, x2, y2]

            output_image = cv2.cvtColor(img_array.copy(), cv2.COLOR_RGB2BGR)

            if len(contour_coords) > 0:
                # Convert to integer contour points
                contour = np.array(contour_coords, dtype=np.int32)

                # Draw contour
                cv2.drawContours(output_image, [contour], -1, (0, 255, 0), 3)

                # Get bounding box for the contour (accurate pixel dimensions of the mask)
                x, y, w_px, h_px = cv2.boundingRect(contour)

                # Draw bounding box on the contour
                cv2.rectangle(output_image, (x, y), (x + w_px, y + h_px), (255, 0, 0), 2)

                # Calculate dimensions in mm
                width_mm = w_px * mm_per_pixel
                height_mm = h_px * mm_per_pixel

                output_image_rgb = cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB)

                col1, col2 = st.columns(2)
                with col1:
                    st.image(output_image_rgb, caption="Processed Image with Outline", use_column_width=True)
                with col2:
                    st.success("Measurements Calculated!")
                    st.write(f"**Width:** {width_mm:.2f} mm")
                    st.write(f"**Height:** {height_mm:.2f} mm")
                    st.write(f"*(Pixel dimensions: {w_px}px x {h_px}px)*")
                    st.write("*(Only the closest pack to the camera is measured.)*")
            else:
                 st.warning("Could not draw contour for the detected object.")
