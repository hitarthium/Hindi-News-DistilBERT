# FILE: src/train.py
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.utils.data import DataLoader
from torch.optim import AdamW
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score
from dataset import KhabarDataset
import os
import json

# --- CONFIGURATION ---
MAX_LEN = 128
BATCH_SIZE = 16  # If your Mac gets hot/slow, change this to 8
EPOCHS = 3
LEARNING_RATE = 2e-5
MODEL_NAME = "distilbert-base-multilingual-cased"
OUTPUT_DIR = "outputs/model_v1"

def train_engine():
    # 1. SETUP DEVICE (Mac Optimization)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("✅ ACCELERATOR DETECTED: Using Apple Metal (MPS)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("✅ ACCELERATOR DETECTED: Using NVIDIA CUDA")
    else:
        device = torch.device("cpu")
        print("⚠️ NO ACCELERATOR: Using CPU (This will be slow)")

    # 2. LOAD DATA
    print("--- LOADING INTEL ---")
    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/val.csv")
    
    # Load Label Map to know num_labels
    with open("outputs/label_map.json", "r") as f:
        label_map = json.load(f)
    num_labels = len(label_map)
    print(f"Detected {num_labels} Categories: {list(label_map.keys())}")

    # 3. INITIALIZE WEAPONS (Tokenizer & Model)
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=num_labels
    )
    model.to(device)

    # 4. PREPARE DATALOADERS
    train_dataset = KhabarDataset(
        train_df['text'].to_numpy(), train_df['label'].to_numpy(), tokenizer, MAX_LEN
    )
    val_dataset = KhabarDataset(
        val_df['text'].to_numpy(), val_df['label'].to_numpy(), tokenizer, MAX_LEN
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    # 5. THE TRAINING LOOP (The Grind)
    print("\n--- STARTING TRAINING SEQUENCE ---")
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        # TRAINING STEP
        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch['input_ids'].to(device)
            mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask=mask, labels=labels)
            
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f"Epoch {epoch+1} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")

        avg_train_loss = total_loss / len(train_loader)
        
        # VALIDATION STEP (Evaluation)
        print(f"\n--- VALIDATING EPOCH {epoch+1} ---")
        model.eval()
        val_preds = []
        val_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(input_ids, attention_mask=mask)
                preds = torch.argmax(outputs.logits, dim=1)
                
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
        
        val_f1 = f1_score(val_labels, val_preds, average='macro')
        print(f"📈 EPOCH {epoch+1} RESULT: Train Loss={avg_train_loss:.4f} | Val F1-Score={val_f1:.4f}")
        
        # SAVE CHECKPOINT
        # ... (Keep the loop code above) ...

    print("\n--- TRAINING FINISHED ---")
    print(f"⭐ Saving Final Model to {OUTPUT_DIR} (Regardless of Score)...")
    
    # FORCE SAVE
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("✅ MISSION COMPLETE. Model artifact secured.")

if __name__ == "__main__":
    train_engine()
    print("\n✅ MISSION COMPLETE. Model saved to outputs/model_v1")

if __name__ == "__main__":
    train_engine()