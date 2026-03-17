# 🛡 Fake Job Posting Detector — Bidirectional LSTM

Detect fraudulent job advertisements in real time using a deep-learning model trained on the
[Kaggle Real / Fake Job Posting dataset](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction).

**Model performance (paper benchmarks):**  
- ✅ 98.71% Accuracy  
- ✅ 0.91 ROC-AUC  
- ✅ 0.89 Precision | 0.83 Recall | 0.86 F1

---

## 📁 Project Structure

```
fake-job-detector/
├── backend/
│   ├── app.py            ← FastAPI server + REST endpoints
│   ├── model.py          ← Bidirectional LSTM architecture (Keras)
│   ├── train_model.py    ← Training pipeline (run once)
│   ├── preprocess.py     ← Text cleaning, tokenization, padding
│   ├── model.h5          ← Saved model (generated after training)
│   └── tokenizer.pkl     ← Saved tokenizer (generated after training)
├── frontend/
│   ├── index.html        ← UI
│   ├── style.css         ← Styling
│   └── script.js         ← API calls + result rendering
├── .github/
│   └── workflows/
│       └── ci-cd.yml     ← GitHub Actions CI/CD
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start — VS Code (No Docker)

### 1. Prerequisites

- Python 3.10+ installed
- VS Code with the **Python** extension

### 2. Clone / open the project

```bash
cd fake-job-detector
```

### 3. Install dependencies (no virtual environment)

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

1. Go to: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
2. Download `fake_job_postings.csv`
3. Place it inside the `backend/` folder

### 5. Train the model

```bash
cd backend
python train_model.py
```

This will:
- Load and preprocess the dataset
- Build the BiLSTM model
- Train for up to 25 epochs (early stopping around epoch 6)
- Save `model.h5` and `tokenizer.pkl` to `backend/`

Training takes ~5–15 minutes on CPU, ~1–3 minutes on GPU.

### 6. Start the API server

```bash
cd backend
python app.py
```

Or with uvicorn directly:

```bash
uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000
```

### 7. Open the frontend

Option A — Open `frontend/index.html` directly in your browser.

Option B — Use VS Code **Live Server** extension:
- Right-click `frontend/index.html` → **Open with Live Server**
- The JS file auto-detects Live Server (port 5500) and points API calls to `localhost:8000`

> **API Docs:** Visit http://localhost:8000/docs for the interactive Swagger UI.

---

## 🐳 Docker

### Build and run

```bash
# Build the image
docker build -t fake-job-detector .

# Run the container
docker run -p 8000:8000 fake-job-detector
```

Then open http://localhost:8000 in your browser.

> **Note:** The Docker image does not include a trained model. Either:
> - Train locally first and copy `model.h5` + `tokenizer.pkl` into `backend/` before building, or
> - Mount a volume: `docker run -p 8000:8000 -v $(pwd)/backend:/app/backend fake-job-detector`

---

## 🔌 API Reference

| Method | Endpoint      | Description                          |
|--------|---------------|--------------------------------------|
| GET    | `/`           | Serve frontend or health-check JSON  |
| GET    | `/health`     | Model + API status                   |
| GET    | `/model-info` | Vocab size, parameters               |
| POST   | `/predict`    | Run fraud detection inference        |

### POST `/predict` — Request body

```json
{
  "title":           "Software Engineer",
  "company_profile": "Acme Corp is ...",
  "description":     "We are looking for ...",
  "requirements":    "3 years of experience ...",
  "benefits":        "Health insurance ...",
  "location":        "New York, NY",
  "industry":        "Technology",
  "salary_range":    "$100,000 – $130,000"
}
```

### Response

```json
{
  "label":       "REAL",
  "probability": 0.0823,
  "confidence":  91.77,
  "message":     "✅ VERY LIKELY REAL: This job posting appears genuine with high confidence."
}
```

---

## 🧠 Model Architecture

```
Input (300 tokens)
    └── Embedding (128-dim)
        └── BiLSTM Layer 1 (64 units × 2 directions)
            └── BiLSTM Layer 2 (32 units × 2 directions)
                └── GlobalMaxPooling1D
                    └── Dense (64, ReLU)
                        └── Dropout (0.3)
                            └── Dense (1, Sigmoid) → P(fake)
```

---

## ⚙️ CI/CD (GitHub Actions)

On every push to `main`, the pipeline:

1. **Lints** Python code with `flake8`
2. **Runs** unit tests with `pytest`
3. **Builds** the Docker image

To enable Docker Hub push, add secrets `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`
and uncomment the `docker-push` job in `.github/workflows/ci-cd.yml`.

---

## 📚 Reference

> Aravind Sasidharan Pillai, *"Detecting Fake Job Postings Using Bidirectional LSTM"*,
> International Research Journal of Modernization in Engineering Technology and Science,
> Vol. 05, Issue 03, March 2023. DOI: 10.56726/IRJMETS35202

Dataset: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
