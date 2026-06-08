import os
import zipfile
import urllib.request
import ssl

def main():
    # Bypass SSL verification for macOS Python installation issues
    ssl._create_default_https_context = ssl._create_unverified_context

    url = "https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip"
    dest_zip = "cats_and_dogs_filtered.zip"
    extract_dir = "data"

    if not os.path.exists(extract_dir):
        os.makedirs(extract_dir)
        
    if not os.path.exists(dest_zip):
        print(f"Downloading {url}...")
        urllib.request.urlretrieve(url, dest_zip)
        print("Download complete.")
    else:
        print("Zip file already exists.")

    print("Extracting dataset...")
    with zipfile.ZipFile(dest_zip, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    print("Extraction complete. Dataset is ready in the 'data' directory.")

if __name__ == "__main__":
    main()
