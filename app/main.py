from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import os

app = FastAPI()

MODEL_NAME = "BAAI/bge-reranker-v2-m3"
DEVICE = int(os.environ.get("CUDA_DEVICE", 0))

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(f"cuda:{DEVICE}")

class RerankRequest(BaseModel):
    query: str
    docs: List[str]

@app.post("/rerank")
def rerank(req: RerankRequest):
    pairs = [[req.query, doc] for doc in req.docs]
    inputs = tokenizer(pairs, padding=True, truncation=True, return_tensors="pt").to(f"cuda:{DEVICE}")

    with torch.no_grad():
        scores = model(**inputs, return_dict=True).logits.view(-1).float()

    ranked = sorted(zip(req.docs, scores.tolist()), key=lambda x: x[1], reverse=True)
    return {"results": [{"doc": d, "score": s} for d, s in ranked]}
