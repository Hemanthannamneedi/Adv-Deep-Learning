
from pydantic import BaseModel, Field


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


class TranslateRequest(TextRequest):
    target_language: str = Field(min_length=2, max_length=50)


class ImproveRequest(TextRequest):
    tone: str = Field(default="professional", max_length=50)


class QARequest(BaseModel):
    question: str = Field(min_length=1, max_length=5000)
    session_id: str = Field(min_length=1, max_length=100)
