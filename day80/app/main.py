
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from contextlib import asynccontextmanager
import time

from app.model import DomainAssistant
from app.memory import ConversationMemory
from app.safety import (
    check_safety,
    safety_response
)


assistant = None
memory = ConversationMemory(max_messages=10)


@asynccontextmanager
async def lifespan(app: FastAPI):

    global assistant

    print("Starting Custom Domain LLM API...")

    assistant = DomainAssistant()

    yield

    print("Shutting down Custom Domain LLM API...")


app = FastAPI(
    title="Custom Domain LLM API",
    description="Python Programming Assistant powered by LoRA fine-tuning",
    version="1.0.0",
    lifespan=lifespan
)


class ChatRequest(BaseModel):

    session_id: str = Field(
        min_length=1,
        max_length=100
    )

    message: str = Field(
        min_length=1,
        max_length=1000
    )


class ChatResponse(BaseModel):

    session_id: str
    response: str
    latency_ms: float
    safety_status: str


@app.get("/")
def home():

    return {
        "message": "Custom Domain LLM API is running",
        "model": "FLAN-T5 Small + LoRA",
        "domain": "Python Programming",
        "docs": "/docs"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy" if assistant else "not_ready",
        "model_loaded": assistant is not None
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    if assistant is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded."
        )

    instruction = request.message.strip()

    if not instruction:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

    # Safety check
    safety = check_safety(instruction)

    if not safety["safe"]:

        memory.add_message(
            request.session_id,
            "user",
            instruction
        )

        response = safety_response()

        memory.add_message(
            request.session_id,
            "assistant",
            response
        )

        return ChatResponse(
            session_id=request.session_id,
            response=response,
            latency_ms=0,
            safety_status="blocked"
        )

    # Retrieve conversation history
    history = memory.build_context(
        request.session_id
    )

    if history:

        full_instruction = (
            f"Previous conversation:\n{history}\n\n"
            f"Current question: {instruction}\n"
            "Answer the current question using relevant context."
        )

    else:

        full_instruction = instruction

    start_time = time.perf_counter()

    try:

        response = assistant.generate(
            full_instruction
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Generation failed: {str(error)}"
        )

    latency = (
        time.perf_counter() - start_time
    ) * 1000

    # Save conversation
    memory.add_message(
        request.session_id,
        "user",
        instruction
    )

    memory.add_message(
        request.session_id,
        "assistant",
        response
    )

    return ChatResponse(
        session_id=request.session_id,
        response=response,
        latency_ms=round(latency, 2),
        safety_status="passed"
    )


@app.get("/memory/{session_id}")
def get_memory(session_id: str):

    return {
        "session_id": session_id,
        "history": memory.get_history(session_id)
    }


@app.delete("/memory/{session_id}")
def delete_memory(session_id: str):

    memory.clear(session_id)

    return {
        "message": "Conversation memory cleared",
        "session_id": session_id
    }
