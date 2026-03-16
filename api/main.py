"""
FastAPI prediction service.

Run locally:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Swagger UI available at http://localhost:8000/docs
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import uvicorn

from src.models.predict import predict_default
from src.config.config  import API_HOST, API_PORT
from src.utils.logger   import get_logger

log = get_logger("api")

# ── App factory ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Loan Default Risk API",
    description=(
        "Predict whether a borrower is likely to default on a loan. "
        "Returns 'High Risk' or 'Low Risk' with a probability score."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────

class LoanApplication(BaseModel):
    """Input features for loan default prediction."""
    Age:               Optional[int]   = Field(None, ge=18, le=100,  example=35)
    Income:            Optional[float] = Field(None, ge=0,           example=55000)
    LoanAmount:        Optional[float] = Field(None, ge=0,           example=15000)
    CreditScore:       Optional[int]   = Field(None, ge=300, le=850, example=680)
    MonthsEmployed:    Optional[int]   = Field(None, ge=0,           example=36)
    NumCreditLines:    Optional[int]   = Field(None, ge=0,           example=3)
    InterestRate:      Optional[float] = Field(None, ge=0, le=50,    example=8.5)
    LoanTerm:          Optional[int]   = Field(None, ge=1,           example=36)
    DTIRatio:          Optional[float] = Field(None, ge=0, le=5,     example=0.35)
    Education:         Optional[str]   = Field(None,                  example="Bachelor's")
    EmploymentType:    Optional[str]   = Field(None,                  example="Full-time")
    MaritalStatus:     Optional[str]   = Field(None,                  example="Married")
    HasMortgage:       Optional[str]   = Field(None,                  example="Yes")
    HasDependents:     Optional[str]   = Field(None,                  example="No")
    LoanPurpose:       Optional[str]   = Field(None,                  example="Auto")
    HasCoSigner:       Optional[str]   = Field(None,                  example="No")

    class Config:
        extra = "allow"   # allow any additional columns present in the training data


class PredictionResponse(BaseModel):
    prediction:  str
    probability: float
    risk_score:  int


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "Loan Default Risk API is running 🚀"}


@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(application: LoanApplication):
    """
    Predict loan default risk.

    - **prediction**: `"High Risk"` or `"Low Risk"`
    - **probability**: probability of default (0–1)
    - **risk_score**: integer 0–100 (higher = riskier)
    """
    try:
        features = {k: v for k, v in application.dict().items() if v is not None}
        result   = predict_default(features)
        log.info("Prediction: %s (prob=%.4f)", result["prediction"], result["probability"])
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        log.error("Prediction error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")


@app.post("/predict/batch", tags=["Prediction"])
def predict_batch(applications: list[LoanApplication]):
    """Predict a batch of loan applications."""
    try:
        records = [
            {k: v for k, v in app.dict().items() if v is not None}
            for app in applications
        ]
        from src.models.predict import predict_batch
        return {"results": predict_batch(records)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Dev server ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("api.main:app", host=API_HOST, port=API_PORT, reload=True)
