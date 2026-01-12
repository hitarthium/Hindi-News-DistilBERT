# FILE: src/make_dataset.py
import pandas as pd
import os
from sklearn.model_selection import train_test_split
import json

# CONFIGURATION
RAW_PATH = "data/raw/hindi_news.csv"
PROCESSED_DIR = "data/processed"
LABEL_MAP_PATH = "outputs/label_map.json"

def process_data():
    print("--- STARTING REFINERY ---")
    df = pd.read_csv(RAW_PATH, on_bad_lines='skip')
    df = df.dropna(subset=['Headline', 'Content', 'Category'])
    df['text'] = df['Headline'].astype(str) + " " + df['Content'].astype(str)
    
    labels = df['Category'].unique()
    label_map = {label: i for i, label in enumerate(labels)}
    df['label'] = df['Category'].map(label_map)
    
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    train_df.to_csv(os.path.join(PROCESSED_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(PROCESSED_DIR, "val.csv"), index=False)
    
    with open(LABEL_MAP_PATH, 'w') as f:
        json.dump(label_map, f)
    print("✅ Refinery Restored.")

if __name__ == "__main__":
    process_data()