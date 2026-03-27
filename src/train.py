import os
import yaml
from ultralytics import YOLO

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def train_model(config):
    dataset_dir = config["data"]["dataset_dir"]
    epochs = config["training"]["epochs"]
    img_size = config["training"]["img_size"]
    batch_size = config["training"]["batch_size"]
    model_name = config["training"]["model_name"]
    best_model_path = config["training"]["best_model_path"]

    dataset_yaml = os.path.join(dataset_dir, "dataset.yaml")
    if not os.path.exists(dataset_yaml):
        print(f"Dataset YAML not found at {dataset_yaml}. Have you run auto-labeling?")
        return

    print("Initializing YOLOv8 Segmentation Model...")
    model = YOLO(model_name)

    print(f"Starting training for {epochs} epochs...")
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        project="runs",
        name="pampers_seg",
        exist_ok=True
    )

    print("Training complete.")

    # Copy the best model to the deploy directory
    trained_best_path = os.path.join("runs", "pampers_seg", "weights", "best.pt")

    # Ensure directory exists for best model
    os.makedirs(os.path.dirname(best_model_path), exist_ok=True)

    if os.path.exists(trained_best_path):
        import shutil
        shutil.copy(trained_best_path, best_model_path)
        print(f"Best model copied to {best_model_path}")
    else:
        print(f"Error: Best model not found at {trained_best_path}")

if __name__ == "__main__":
    config = load_config()
    train_model(config)
