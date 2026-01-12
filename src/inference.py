# FILE: src/inference.py
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import json
import numpy as np

# CONFIGURATION
MODEL_PATH = "outputs/model_v1"  # Where we saved the best model
LABEL_MAP_PATH = "outputs/label_map.json"
MAX_LEN = 128

def predict_live():
    # 1. LOAD ARTIFACTS
    print("--- LOADING NEURAL NETWORK ---")
    
    # Load the Map (Number -> Text)
    # We need to reverse it: {0: "Sports"} instead of {"Sports": 0}
    with open(LABEL_MAP_PATH, "r") as f:
        label_map = json.load(f)
    id2label = {v: k for k, v in label_map.items()}
    
    # Load Model & Tokenizer
    # We use 'cpu' for inference because it's just one sentence (fast enough)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_PATH)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()
    
    print("✅ SYSTEM READY. Enter a Hindi Headline (or 'q' to quit).")
    print("-" * 50)

    # 2. LIVE INTERACTION LOOP
    while True:
        text = input("\n📝 Enter Hindi Text: ")
        
        if text.lower() == 'q':
            break
            
        # Tokenize
        inputs = tokenizer(
            text, 
            return_tensors="pt", 
            max_length=MAX_LEN, 
            padding="max_length", 
            truncation=True
        )
        
        # Move to Device
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            predicted_id = torch.argmax(logits, dim=1).item()
            
        # Decode
        prediction = id2label[predicted_id]
        confidence = torch.softmax(logits, dim=1).max().item()
        
        print(f"🤖 PREDICTION: {prediction.upper()} ({confidence:.2%} confidence)")

if __name__ == "__main__":
    predict_live()