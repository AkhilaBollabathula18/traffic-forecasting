import requests
import gzip
import shutil
import os

# UCI Repository URL for Metro Interstate Traffic Volume
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00492/Metro_Interstate_Traffic_Volume.csv.gz"
RAW_PATH = "data/raw/Metro_Interstate_Traffic_Volume.csv.gz"
EXTRACTED_PATH = "data/raw/Metro_Interstate_Traffic_Volume.csv"

def download_and_extract():
    print(f"Downloading from {URL}...")
    response = requests.get(URL, stream=True)
    if response.status_code == 200:
        with open(RAW_PATH, 'wb') as f:
            f.write(response.content)
        print("Download complete.")
        
        print("Extracting...")
        with gzip.open(RAW_PATH, 'rb') as f_in:
            with open(EXTRACTED_PATH, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
        print(f"Success! Data saved to {EXTRACTED_PATH}")
        
        # Cleanup compressed file
        os.remove(RAW_PATH)
    else:
        print("Failed to download data.")

if __name__ == "__main__":
    download_and_extract()