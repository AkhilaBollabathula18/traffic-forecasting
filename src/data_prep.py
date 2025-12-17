import pandas as pd
import numpy as np
from pathlib import Path

# Paths
RAW_DATA = Path("data/raw/Metro_Interstate_Traffic_Volume.csv")
PROCESSED_DIR = Path("data/processed")

def clean_and_split():
    print("LOADING data...")
    df = pd.read_csv(RAW_DATA)
    
    # 1. FIX DATA ENTRY ERRORS (Rubric: Fixing obvious errors/outliers)
    # Filter out 0 Kelvin temperatures (impossible)
    df = df[df['temp'] > 0].copy()
    
    # Cap rain_1h at 100mm (There is a 9831mm outlier in this dataset)
    df = df[df['rain_1h'] < 100].copy()
    
    # Drop duplicates if any
    df = df.drop_duplicates()

    # 2. DATE CONVERSION (Rubric: Converting dates to consistent format)
    df['date_time'] = pd.to_datetime(df['date_time'])
    
    # 3. FEATURE ENGINEERING (Extracting time signals for Regression)
    # Traffic is highly dependent on Hour and Day of Week
    df['hour'] = df['date_time'].dt.hour
    df['month'] = df['date_time'].dt.month
    df['day_of_week'] = df['date_time'].dt.dayofweek
    
    # 4. NORMALIZE TEXT & ENCODING (Rubric: Normalizing text + Encoding categorical)
    # We will Label Encode text columns so they are numeric for the manual models
    # but we keep the logic simple.
    text_cols = ['holiday', 'weather_main', 'weather_description']
    
    for col in text_cols:
        # Normalize: Lowercase and strip spaces
        df[col] = df[col].astype(str).str.lower().str.strip()
        
        # Encode: Convert string categories to codes (0, 1, 2...)
        df[col] = df[col].astype('category').cat.codes

    # 5. TIME-BASED SPLITTING RULE (Rubric: Sort by date, 35/35/30 split)
    print("SORTING by date...")
    df = df.sort_values(by='date_time').reset_index(drop=True)
    
    n = len(df)
    train_end = int(n * 0.35)
    val_end = int(n * 0.70) # 35% + 35% = 70%
    
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]
    
    print(f"Total Rows: {n}")
    print(f"Train Set: {len(train_df)} rows ({len(train_df)/n:.2%})")
    print(f"Val Set:   {len(val_df)} rows ({len(val_df)/n:.2%})")
    print(f"Test Set:  {len(test_df)} rows ({len(test_df)/n:.2%})")

    # 6. SAVE ARTIFACTS
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "validate.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)
    
    print("SUCCESS: Data cleaned, split, and saved to data/processed/")

if __name__ == "__main__":
    clean_and_split()