import os
import shutil
import gdown
import yaml
import zipfile

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def download_data(config):
    raw_dir = config["data"]["raw_dir"]
    gdrive_link = config["data"].get("gdrive_link", "")
    local_path = config["data"].get("local_path", "")

    if not os.path.exists(raw_dir):
        os.makedirs(raw_dir)

    if local_path and os.path.exists(local_path):
        print(f"Copying files from local path {local_path} to {raw_dir}...")
        for filename in os.listdir(local_path):
            src_file = os.path.join(local_path, filename)
            dst_file = os.path.join(raw_dir, filename)
            if os.path.isfile(src_file):
                shutil.copy(src_file, dst_file)
        print("Local file copy completed.")

    elif gdrive_link:
        print(f"Downloading from Google Drive link: {gdrive_link}...")
        # Assuming the link points to a zip file or a folder
        # For simplicity, we assume a zip file download and extract it to raw_dir
        # This part requires gdown to handle the link properly.
        # If it's a folder, gdown needs the folder ID and --folder flag.
        try:
            download_path = os.path.join(raw_dir, "dataset.zip")
            gdown.download(gdrive_link, download_path, quiet=False, fuzzy=True)
            if os.path.exists(download_path):
                print(f"Extracting {download_path}...")
                with zipfile.ZipFile(download_path, 'r') as zip_ref:
                    zip_ref.extractall(raw_dir)
                os.remove(download_path)
                print("Download and extraction completed.")
        except Exception as e:
            print(f"Error downloading from Google Drive: {e}")
    else:
        print("No local path or Google Drive link provided. Assuming images are already placed in data/raw.")

if __name__ == "__main__":
    config = load_config()
    download_data(config)
