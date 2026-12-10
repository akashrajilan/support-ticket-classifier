from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
import torch
from transformers import pipeline

MODEL_DIR = Path("artifacts/distilbert-ticket-classifier")


class TicketRequest(BaseModel):
    text: str = Field(..., description="Customer support ticket message")

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Ticket text must not be empty or whitespace-only.")
        return cleaned


class PredictionItem(BaseModel):
    label: str
    score: float


class TicketResponse(BaseModel):
    label: str
    score: float
    all_scores: List[PredictionItem]


classifier = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global classifier
    device = 0 if torch.cuda.is_available() else -1
    classifier = pipeline(
        "text-classification",
        model=str(MODEL_DIR),
        tokenizer=str(MODEL_DIR),
        device=device,
        top_k=None,
        truncation=True,
        max_length=128,
    )
    yield
    classifier = None


app = FastAPI(title="Support Ticket Classifier API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> Dict[str, object]:
    return {"status": "ok", "model_loaded": classifier is not None}


@app.post("/predict", response_model=TicketResponse)
def predict_ticket(payload: TicketRequest) -> TicketResponse:
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    results = classifier(payload.text)
    scores_list = results[0] if isinstance(results[0], list) else results
    ranked = sorted(scores_list, key=lambda item: item["score"], reverse=True)

    return TicketResponse(
        label=ranked[0]["label"],
        score=float(ranked[0]["score"]),
        all_scores=[
            PredictionItem(label=item["label"], score=float(item["score"]))
            for item in ranked
        ],
    )
