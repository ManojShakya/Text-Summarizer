# summarizer_api.py
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from transformers import pipeline
import asyncio

# Initialize FastAPI app
app = FastAPI(title="Async Text Summarizer API", version="1.0")

# Load summarization model once (better performance)
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")


# Request model for single summarization
class SummarizeRequest(BaseModel):
    text: str
    max_len: int = 130
    min_len: int = 30


# Request model for batch summarization
class BatchSummarizeRequest(BaseModel):
    texts: List[str]
    max_len: int = 130
    min_len: int = 30


@app.get("/")
async def root():
    return {"message": "Welcome to the Async Text Summarizer API 🚀"}


@app.post("/summarize")
async def summarize(request: SummarizeRequest):
    """
    Asynchronously summarize a single text
    """
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: summarizer(
            request.text,
            max_length=request.max_len,
            min_length=request.min_len,
            do_sample=False
        )
    )
    return {"summary": result[0]['summary_text']}


@app.post("/batch_summarize")
async def batch_summarize(request: BatchSummarizeRequest):
    """
    Asynchronously summarize a batch of texts
    """
    loop = asyncio.get_event_loop()

    async def summarize_one(text: str):
        return await loop.run_in_executor(
            None,
            lambda: summarizer(
                text,
                max_length=request.max_len,
                min_length=request.min_len,
                do_sample=False
            )
        )

    # Run all summaries concurrently
    tasks = [summarize_one(text) for text in request.texts]
    results = await asyncio.gather(*tasks)

    summaries = [res[0]['summary_text'] for res in results]
    return {"summaries": summaries}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=6060, reload=True)
