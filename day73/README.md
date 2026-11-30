# LLM API Chatbot – Day 73

A Python conversational chatbot integrated with the OpenAI API.

## Features

- OpenAI API integration
- Multi-turn conversation history
- Streaming responses
- Token counting
- API cost estimation
- Retry logic and error handling
- Conversation history saving
- Reset and exit commands

## Technologies

- Python
- OpenAI SDK
- Responses API
- tiktoken
- python-dotenv

## Installation

```bash
py -m pip install -r requirements.txt
```

## API Configuration

Create a `.env` file:

```text
OPENAI_API_KEY=your_api_key
```

Never upload your API key to GitHub.

## Run the Chatbot

```bash
py chatbot.py
```

## Commands

- `/save` – Save conversation
- `/reset` – Clear conversation
- `/exit` – Exit chatbot

## Project Structure

```text
day73/
├── chatbot.py
├── token_utils.py
├── requirements.txt
├── .env
├── .gitignore
├── outputs/
│   └── chat_history.json
└── docs/
    └── assignment.md
```

## Learning Outcomes

- Integrating commercial LLM APIs
- Maintaining multi-turn conversation context
- Implementing streaming responses
- Estimating token usage and API costs
- Managing API errors and retries
