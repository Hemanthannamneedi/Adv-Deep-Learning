# Day 75 – LLM Powered Application

A multi-endpoint AI application built with FastAPI and the OpenAI Responses API.

## Features

- Text summarization
- Language translation
- Writing improvement
- Question answering
- Session-based conversation memory
- Error handling and API retries
- Token usage tracking
- Request latency metrics
- Interactive Swagger documentation

## Technologies

- Python
- FastAPI
- OpenAI API
- Pydantic
- Uvicorn
- Python-dotenv

## Installation

```bash
py -m pip install -r requirements.txt
```

## Environment Setup

Create a `.env` file and configure:

```env
OPENAI_API_KEY=your_api_key
OPENAI_MODEL=gpt-5.5
```

## Run Application

```bash
py -m uvicorn app.main:app --reload
```

## API Documentation

Open `http://127.0.0.1:8000/docs`.

## Main Endpoints

| Endpoint        | Description                    |
| --------------- | ------------------------------ |
| POST /summarize | Summarize text                 |
| POST /translate | Translate text                 |
| POST /improve   | Improve writing                |
| POST /qa        | Question answering with memory |
| GET /metrics    | Performance metrics            |

## Project Structure

```text
day75/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── prompts.py
│   └── schemas.py
├── docs/
│   ├── api_documentation.md
│   ├── usage_examples.md
│   ├── cost_analysis.md
│   └── performance_benchmarks.md
├── outputs/
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── assignment.md
```

## Learning Outcomes

- Built a multi-endpoint LLM application.
- Integrated prompt engineering with FastAPI.
- Implemented conversation memory.
- Added API error handling and retry configuration.
- Tracked token usage and request latency.
- Prepared deployment and usage documentation.

## Limitations

Conversation memory is temporary and stored in process memory. Production deployment requires persistent shared storage and additional security controls.
