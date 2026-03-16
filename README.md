# 🏦 Loan Default Risk — End-to-End ML System

> A production-ready machine learning system that predicts whether a borrower will default on a loan.  
> Includes data pipeline, model training, REST API, and an interactive Streamlit UI.

---

## 📁 Project Structure

```
loan-default-ml-project/
├── data/
│   ├── raw/                  ← extracted CSV lives here
│   └── processed/            ← preprocessed snapshots
├── notebooks/
│   └── exploratory_analysis.ipynb
├── src/
│   ├── config/config.py      ← all settings & paths
│   ├── data/
│   │   ├── unzip_dataset.py
│   │   ├── load_data.py
│   │   └── preprocess_data.py
│   ├── features/
│   │   ├── feature_engineering.py
│   │   └── eda.py
│   ├── models/
│   │   ├── train_model.py
│   │   ├── evaluate_model.py
│   │   └── predict.py
│   ├── pipelines/
│   │   └── training_pipeline.py
│   └── utils/logger.py
├── api/main.py               ← FastAPI service
├── app/streamlit_app.py      ← Streamlit UI
├── scripts/run_training.py   ← training entry-point
├── tests/test_pipeline.py    ← pytest smoke tests
├── models/best_model.pkl     ← saved after training
├── reports/figures/          ← EDA & evaluation plots
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── main.py                   ← unified CLI entry-point
```

---

## ⚡ Quick Start

### 1. Prerequisites

- Python 3.11+
- `Loan_default.csv.zip` placed in the **project root**

### 2. Create virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Run Locally

### Train the model

```bash
python scripts/run_training.py
# or
python main.py --train
```

This will:
1. Unzip `Loan_default.csv.zip` → `data/raw/`
2. Run feature engineering
3. Generate EDA plots → `reports/figures/`
4. Train 5 models (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost)
5. Evaluate and select the best model by ROC-AUC
6. Save `models/best_model.pkl` and `models/preprocessor.pkl`

---

### Start the FastAPI server

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
# or
python main.py --api
```

- Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
- ReDoc:       [http://localhost:8000/redoc](http://localhost:8000/redoc)

**Example request:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 35,
    "Income": 55000,
    "LoanAmount": 15000,
    "CreditScore": 680,
    "MonthsEmployed": 36,
    "InterestRate": 8.5,
    "LoanTerm": 36,
    "DTIRatio": 0.35
  }'
```

**Response:**

```json
{
  "prediction": "Low Risk",
  "probability": 0.2341,
  "risk_score": 23
}
```

---

### Launch the Streamlit UI

```bash
streamlit run app/streamlit_app.py
# or
python main.py --ui
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🧪 Run Tests

```bash
pytest tests/ -v
```

---

## 🐳 Docker Deployment

### Build & run with Docker Compose

```bash
docker-compose up --build
```

| Service    | URL                          |
|------------|------------------------------|
| FastAPI    | http://localhost:8000/docs   |
| Streamlit  | http://localhost:8501        |

### Build single image

```bash
docker build -t loan-default-risk .
docker run -p 8000:8000 loan-default-risk
```

---

## ☁️ Deploy From GitHub With Render

This is the easiest full deployment path for this repository because it can host both the FastAPI API and the Streamlit UI directly from your GitHub repo.

### 1. Push the latest code to GitHub

```bash
git add .
git commit -m "Add Render deployment configuration"
git push
```

### 2. Deploy on Render

1. Sign in to [Render](https://render.com/)
2. Click **New +** → **Blueprint**
3. Connect your GitHub account and select this repository
4. Render will detect `render.yaml` and create:
  - `loan-default-api`
  - `loan-default-ui`
5. Click **Apply** to deploy both services

The Streamlit app will automatically call the API using Render's internal network.

### 3. Open the deployed app

After the deploy finishes, open the `loan-default-ui` service URL in Render.

Notes:
- The trained model artefacts in `models/` are committed so prediction works in production.
- Free plans may spin down after inactivity, so the first request can be slow.

---

## 🤖 Models Trained

| Model               | Description                         |
|---------------------|-------------------------------------|
| Logistic Regression | Linear baseline                     |
| Decision Tree       | Interpretable tree classifier       |
| Random Forest       | Ensemble of 200 trees               |
| Gradient Boosting   | Sequential boosting ensemble        |
| XGBoost             | Optimised gradient boosting (fast)  |

Best model is selected automatically by **ROC-AUC score**.

---

## 📊 Evaluation Metrics

- Accuracy · Precision · Recall · F1-score
- ROC-AUC
- Confusion Matrix
- ROC Curves (all models)
- Feature Importance (tree-based models)

All charts are saved to `reports/figures/`.

---

## ⚙️ Configuration

Edit `src/config/config.py` to adjust:

| Setting          | Default          | Description                 |
|------------------|------------------|-----------------------------|
| `TEST_SIZE`      | `0.20`           | Train/test split ratio      |
| `RANDOM_STATE`   | `42`             | Reproducibility seed        |
| `TARGET_COLUMN`  | `"Default"`      | Name of the target column   |
| `API_PORT`       | `8000`           | FastAPI port                |

---

## 📄 License

MIT — free to use for personal and commercial projects.
