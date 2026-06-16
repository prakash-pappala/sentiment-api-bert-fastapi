from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI(title="Sentiment Analysis API")

classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)


class TextInput(BaseModel):
    text: str


class BatchInput(BaseModel):
    texts: list[str]


@app.get("/")
def root():
    return {"message": "Sentiment Analysis API is running"}


@app.post("/predict")
def predict(input: TextInput):
    result = classifier(input.text)[0]
    return {
        "text": input.text,
        "sentiment": result["label"],
        "confidence": round(result["score"], 4)
    }


@app.post("/predict/batch")
def predict_batch(input: BatchInput):
    results = classifier(input.texts)
    return [
        {
            "text": text,
            "sentiment": result["label"],
            "confidence": round(result["score"], 4)
        }
        for text, result in zip(input.texts, results)
    ]
