
import os
import time
import logging
from collections import defaultdict, deque
from typing import Deque

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from openai import OpenAI, APIError, RateLimitError, APITimeoutError
from starlette.concurrency import run_in_threadpool

from app.prompts import PROMPTS
from app.schemas import (
    TextRequest,
    TranslateRequest,
    ImproveRequest,
    QARequest
)

# --------------------------------
# Configuration
# --------------------------------

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-5.5")

if not API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY is missing. Check your .env file."
    )

client = OpenAI(
    api_key=API_KEY,
    timeout=60.0,
    max_retries=2
)

app = FastAPI(
    title="LLM Powered Application",
    description="Multi-endpoint AI application using FastAPI and OpenAI.",
    version="1.0.0"
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --------------------------------
# Conversation memory
# --------------------------------

conversation_memory: dict[str, Deque[dict]] = defaultdict(
    lambda: deque(maxlen=10)
)

# --------------------------------
# Request metrics
# --------------------------------

request_metrics = {
    "total_requests": 0,
    "total_latency_seconds": 0.0,
    "successful_requests": 0,
    "failed_requests": 0,
    "total_input_tokens": 0,
    "total_output_tokens": 0
}


@app.middleware("http")
async def measure_latency(request: Request, call_next):

    start = time.perf_counter()

    try:
        response = await call_next(request)
        request_metrics["successful_requests"] += (
            1 if response.status_code < 400 else 0
        )
        request_metrics["failed_requests"] += (
            1 if response.status_code >= 400 else 0
        )
        return response

    except Exception:
        request_metrics["failed_requests"] += 1
        raise

    finally:
        elapsed = time.perf_counter() - start
        request_metrics["total_requests"] += 1
        request_metrics["total_latency_seconds"] += elapsed

        logger.info(
            "%s %s completed in %.3f seconds",
            request.method,
            request.url.path,
            elapsed
        )


# --------------------------------
# Shared LLM function
# --------------------------------

def generate_response(instructions: str, user_input: str):

    try:
        response = client.responses.create(
            model=MODEL,
            instructions=instructions,
            input=user_input,
            max_output_tokens=1000
        )

        text = response.output_text

        if not text:
            raise HTTPException(
                status_code=502,
                detail="The AI model returned an empty response."
            )

        usage = response.usage

        input_tokens = usage.input_tokens if usage else 0
        output_tokens = usage.output_tokens if usage else 0

        request_metrics["total_input_tokens"] += input_tokens
        request_metrics["total_output_tokens"] += output_tokens

        return {
            "response": text,
            "model": MODEL,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens
            }
        }

    except HTTPException:
        raise

    except RateLimitError:
        logger.exception("OpenAI rate limit error")
        raise HTTPException(
            status_code=429,
            detail="AI service rate limit reached. Try again later."
        )

    except APITimeoutError:
        logger.exception("OpenAI timeout")
        raise HTTPException(
            status_code=504,
            detail="AI service request timed out."
        )

    except APIError:
        logger.exception("OpenAI API error")
        raise HTTPException(
            status_code=502,
            detail="AI service temporarily failed."
        )

    except Exception:
        logger.exception("Unexpected generation error")
        raise HTTPException(
            status_code=500,
            detail="An unexpected server error occurred."
        )


# --------------------------------
# Home and health endpoints
# --------------------------------

@app.get("/")
def home():
    return {
        "message": "LLM Powered Application is running",
        "docs": "/docs",
        "available_endpoints": [
            "/summarize",
            "/translate",
            "/improve",
            "/qa"
        ]
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": MODEL
    }


# --------------------------------
# 1. Summarize endpoint
# --------------------------------

@app.post("/summarize")
async def summarize(request: TextRequest):

    result = await run_in_threadpool(
        generate_response,
        PROMPTS["summarize"],
        request.text
    )

    return {
        "task": "summarization",
        **result
    }


# --------------------------------
# 2. Translate endpoint
# --------------------------------

@app.post("/translate")
async def translate(request: TranslateRequest):

    instructions = (
        PROMPTS["translate"]
        + f"\nTarget language: {request.target_language}"
    )

    result = await run_in_threadpool(
        generate_response,
        instructions,
        request.text
    )

    return {
        "task": "translation",
        "target_language": request.target_language,
        **result
    }


# --------------------------------
# 3. Improve writing endpoint
# --------------------------------

@app.post("/improve")
async def improve(request: ImproveRequest):

    instructions = (
        PROMPTS["improve"]
        + f"\nRequested tone: {request.tone}"
    )

    result = await run_in_threadpool(
        generate_response,
        instructions,
        request.text
    )

    return {
        "task": "writing improvement",
        "tone": request.tone,
        **result
    }


# --------------------------------
# 4. QA endpoint with memory
# --------------------------------

@app.post("/qa")
async def question_answering(request: QARequest):

    history = conversation_memory[request.session_id]

    conversation_input = []

    for message in history:
        conversation_input.append(message)

    conversation_input.append({
        "role": "user",
        "content": request.question
    })

    result = await run_in_threadpool(
        generate_response,
        PROMPTS["qa"],
        conversation_input
    )

    history.append({
        "role": "user",
        "content": request.question
    })

    history.append({
        "role": "assistant",
        "content": result["response"]
    })

    return {
        "task": "question answering",
        "session_id": request.session_id,
        **result
    }


# --------------------------------
# Clear conversation memory
# --------------------------------

@app.delete("/qa/memory/{session_id}")
def clear_memory(session_id: str):

    conversation_memory.pop(session_id, None)

    return {
        "message": "Conversation memory cleared",
        "session_id": session_id
    }


# --------------------------------
# Performance metrics
# --------------------------------

@app.get("/metrics")
def metrics():

    total = request_metrics["total_requests"]

    average_latency = (
        request_metrics["total_latency_seconds"] / total
        if total else 0
    )

    return {
        **request_metrics,
        "average_latency_seconds": round(average_latency, 3),
        "memory_sessions": len(conversation_memory)
    }
