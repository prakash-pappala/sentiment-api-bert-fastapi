# Sentiment Analysis REST API

A production-ready REST API for sentiment analysis using fine-tuned DistilBERT and FastAPI.

## Setup

pip install -r requirements.txt

Run the API:

uvicorn main:app --reload

API will be available at http://localhost:8000

## Endpoints

- GET / — health check
- POST /predict — single text sentiment
- POST /predict/batch — multiple texts at once

## Example

Single prediction:
```
POST http://localhost:8000/predict
{"text": "This product is amazing!"}
```

Response:
```
{"text": "This product is amazing!", "sentiment": "POSITIVE", "confidence": 0.9998}
```

Batch prediction:
```
POST http://localhost:8000/predict/batch
{"texts": ["I love this!", "This is terrible"]}
```

## Docs

FastAPI auto-generates interactive docs at:
http://localhost:8000/docs

## Stack

- DistilBERT (HuggingFace)
- FastAPI
- PyTorch
