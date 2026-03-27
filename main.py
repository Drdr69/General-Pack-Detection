import os
import sys
import yaml

from src.download_data import download_data
from src.auto_label import run_auto_labeling
from src.train import train_model

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def main():
    print("=============================================")
    print(" Automated Measurement of Pampers Packs ")
    print("=============================================")

    config = load_config()

    # Step 1: Download or copy data
    print("\n--- Step 1: Data Preparation ---")
    download_data(config)

    # Step 2: Auto-label images using zero-shot detection
    print("\n--- Step 2: Auto-labeling Dataset ---")
    run_auto_labeling(config)

    # Step 3: Train YOLOv8-Seg model
    print("\n--- Step 3: Training Model ---")
    train_model(config)

    print("\n=============================================")
    print(" Pipeline Execution Complete! ")
    print(" You can now run the Streamlit interface: ")
    print(" streamlit run app.py ")
    print("=============================================")

if __name__ == "__main__":
    main()
