# Customer Support Ticket Classifier

An end-to-end NLP classification system built with Python, Hugging Face Transformers, FastAPI, and Streamlit. It routes customer support tickets across five operational queues (`ACCOUNT`, `CANCEL`, `ORDER`, `PAYMENT`, and `REFUND`), benchmarks a TF-IDF + Logistic Regression baseline against a fine-tuned DistilBERT model, and exposes validated predictions through a REST API and interactive web UI.

## Evaluation & Visuals

### Confusion Matrix (Held-Out Test Set — 2,128 Tickets)
![DistilBERT Confusion Matrix](artifacts/confusion_matrix_distilbert.png)

### Model Benchmark Comparison
| Model | Validation Macro F1 | Held-Out Test Macro F1 | Test Accuracy | Test Errors (out of 2,128) |
| :--- | :---: | :---: | :---: | :---: |
| TF-IDF (1–2 n-grams) + Logistic Regression | `0.9956` | `0.9979` | — | — |
| Fine-Tuned DistilBERT (`distilbert-base-uncased`, 3 epochs) | `1.0000` | `0.9990` | `0.9995` | `1` |

### Per-Category Test Performance (DistilBERT)
| Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `ACCOUNT` | `1.0000` | `1.0000` | `1.0000` | 817 |
| `CANCEL` | `0.9930` | `1.0000` | `0.9965` | 142 |
| `ORDER` | `1.0000` | `1.0000` | `1.0000` | 476 |
| `PAYMENT` | `1.0000` | `0.9967` | `0.9983` | 299 |
| `REFUND` | `1.0000` | `1.0000` | `1.0000` | 394 |

## Key Features
- Reproducible data curation pipeline (`70 / 15 / 15` stratified split after deduplication) on the Bitext Customer Support dataset
- Classical ML baseline (`TfidfVectorizer` + `LogisticRegression`) saved via `joblib` for direct benchmark comparison
- Full supervised fine-tuning of `distilbert-base-uncased` with `fp16` mixed precision and automatic best-checkpoint selection (`metric_for_best_model="macro_f1"`)
- Held-out test evaluation script generating classification reports, confusion matrix heatmaps, and error inspection logs
- FastAPI REST backend with lifespan model loading, Pydantic request/response schemas, and `422` validation on blank/whitespace inputs
- Interactive Streamlit frontend displaying top predicted queue, confidence score, and full 5-class probability distribution

## Architecture
[Streamlit UI (src/app.py)] -> POST /predict {"text": "..."} -> [FastAPI Service (src/api.py)] -> [Fine-Tuned DistilBERT Pipeline] -> Ranked 5-Class Probabilities (JSON)

## Project Structure
support-ticket-classifier/
├── artifacts/
│   ├── baseline/
│   │   └── tfidf_logreg.joblib
│   ├── distilbert-ticket-classifier/
│   └── confusion_matrix_distilbert.png
├── data/
│   └── processed/
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
├── notebooks/
│   └── 01_data_and_tokenizer.ipynb
├── src/
│   ├── train_baseline.py
│   ├── train_distilbert.py
│   ├── evaluate.py
│   ├── api.py
│   └── app.py
├── .gitignore
├── README.md
└── requirements.txt

## Tech Stack
- **Language:** Python 3.12
- **Deep Learning & NLP:** PyTorch (CUDA), Hugging Face `transformers`, `datasets`, `accelerate`
- **Classical ML & Metrics:** `scikit-learn`, `pandas`, `numpy`, `joblib`
- **Visualization:** `matplotlib`, `seaborn`
- **Backend & Frontend:** `FastAPI`, `Uvicorn`, `Pydantic`, `Streamlit`, `requests`

## Local Setup

### 1. Clone the repository
git clone https://github.com/akashrajilan/support-ticket-classifier.git
cd support-ticket-classifier

### 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

### 3. Install dependencies
pip install -r requirements.txt

## Training & Evaluation

### Train TF-IDF + Logistic Regression Baseline
python src\train_baseline.py

### Fine-Tune DistilBERT
python src\train_distilbert.py --sanity
python src\train_distilbert.py --epochs 3 --batch-size 16

### Evaluate Both Models on Held-Out Test Set
python src\evaluate.py

## Run the REST API & Streamlit UI

### Terminal 1 — Start FastAPI Backend
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000

### Terminal 2 — Launch Streamlit Frontend
streamlit run src\app.py

## API Reference

### Health Check
GET /health
Response: {"status": "ok", "model_loaded": true}

### Classify Support Ticket
POST /predict
Content-Type: application/json
Request body: {"text": "I want a refund for my damaged item"}
Response: {"label": "REFUND", "score": 0.9997, "all_scores": [{"label": "REFUND", "score": 0.9997}, {"label": "ORDER", "score": 0.0002}, {"label": "PAYMENT", "score": 0.0001}, {"label": "CANCEL", "score": 0.0}, {"label": "ACCOUNT", "score": 0.0}]}
Blank or whitespace-only payloads are rejected with HTTP 422 Unprocessable Entity.

## Current Limitations
- **Clean template bias:** Structured phrasing in the Bitext dataset means informal slang ("pls check my last bill bro, looks wrong") or ultra-short inputs ("Charged twice") can lower confidence (~49.9%) or produce high-confidence out-of-distribution shifts.
- **Single-label assumption:** Multi-intent tickets (such as canceling an order and disputing a card charge) split probability mass across categories rather than routing to multiple queues.
- **No confidence fallback:** `/predict` always returns the top-scoring class without routing low-confidence or close-margin predictions to human triage.
- **Local artifact storage:** Fine-tuned model artifacts are stored locally rather than pulled from a remote model registry.

## Planned V2 Improvements
- Confidence thresholding (`score < 0.75` or small top-1/top-2 margin) to route ambiguous tickets to a `HUMAN_REVIEW` fallback queue
- Multi-label classification (`BCEWithLogitsLoss`) and noisy/slang data augmentation for mixed-intent tickets
- Automated `pytest` suite covering API schema validation and inference edge cases
- Docker packaging (`Dockerfile`) for portable deployment