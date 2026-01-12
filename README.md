# Hindi News Classification with DistilBERT 🇮🇳

A Deep Learning pipeline for classifying Hindi news headlines into categories (Sports, Business, International, etc.) using `distilbert-base-multilingual-cased`.

## 🚀 Project Overview
* **Model:** Fine-tuned [DistilBERT Multilingual](https://huggingface.co/distilbert-base-multilingual-cased)
* **Dataset:** BBC Hindi News / Local Hindi Corpus
* **Performance:** ~88% Confidence on high-frequency classes (Entertainment); ~60% F1-Score (Macro) on first pass.
* **Tech Stack:** PyTorch, HuggingFace Transformers, Scikit-Learn, Pandas.

## 📂 Project Structure
```text
├── data/               # Raw and processed datasets
├── outputs/            # Saved models and logs
├── src/
│   ├── make_dataset.py # Data cleaning & splitting
│   ├── dataset.py      # Custom PyTorch Dataset class
│   ├── train.py        # Training loop with Accelerator (MPS/CUDA) support
│   └── inference.py    # Real-time CLI prediction script
├── requirements.txt    # Dependencies
└── README.md
🛠️ Setup & Installation
Clone the Repository:

Bash
git clone <YOUR_GITHUB_REPO_LINK_HERE>
cd Hindi-News-Classification
Create Virtual Environment:

Bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
Install Dependencies:

Bash
pip install -r requirements.txt
⚡ Usage
1. Data Preparation

Place your raw Hindi News CSV (e.g., hindi_news.csv) in data/raw/. The script cleans the text and creates train/validation splits.

Bash
python3 src/make_dataset.py
2. Training the Model

Runs the training loop for 3 epochs (configurable). It automatically detects Apple Metal (MPS) or CUDA for acceleration.

Bash
python3 src/train.py
Artifacts are saved to outputs/model_v1.

3. Inference (Live Demo)

Run the inference script to classify Hindi text in real-time.

Bash
python3 src/inference.py
Example Input:

"विराट कोहली ने शतक जड़ा" (Virat Kohli scores a century)

Output:

PREDICTION: SPORTS (92.4% Confidence)

📊 Model Performance
The model handles code-switching (Hindi/English mix) and pure Hindi script.

Strongest Class: Entertainment (Due to high volume of training data).

Areas for Improvement: "Business" vs "National" distinction requires balanced sampling in future versions.

🤝 Contact
Built by Hitarth as a prototype for NLP research applications.


---