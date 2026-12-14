
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.app.services.risk_engine import analyze_url_with_model


app = FastAPI(
    title="PhishingGuard AI",
    description="AI-powered URL security analysis API",
    version="2.0.0"
)


class URLRequest(BaseModel):
    url: str = Field(
        min_length=1,
        max_length=2048,
        description="URL to analyze"
    )


@app.get("/")
def home():
    return {
        "message": "Welcome to PhishingGuard AI",
        "status": "Backend is running",
        "model": "Random Forest V2"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": "V2 loaded"
    }


@app.post("/analyze-url")
def analyze_url(request: URLRequest):
    try:
        result = analyze_url_with_model(request.url)

        return {
            "url": request.url,
            "model": "Random Forest V2",
            **result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
