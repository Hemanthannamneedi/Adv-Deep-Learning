# LLM Powered Application – API Documentation

## Base URL

Local development: `http://127.0.0.1:8000`

Interactive API documentation: `/docs`

## Endpoints

| Method | Endpoint                  | Purpose                                |
| ------ | ------------------------- | -------------------------------------- |
| GET    | `/`                       | Application information                |
| GET    | `/health`                 | Health status                          |
| POST   | `/summarize`              | Summarize text                         |
| POST   | `/translate`              | Translate text                         |
| POST   | `/improve`                | Improve writing                        |
| POST   | `/qa`                     | Ask questions with conversation memory |
| DELETE | `/qa/memory/{session_id}` | Clear a conversation                   |
| GET    | `/metrics`                | View performance metrics               |

## Request examples

### POST /summarize

```json
{
  "text": "Your long text goes here."
}
```

### POST /translate

```json
{
  "text": "Good morning",
  "target_language": "Telugu"
}
```

### POST /improve

```json
{
  "text": "i am learning python",
  "tone": "professional"
}
```

### POST /qa

```json
{
  "question": "Explain Python functions.",
  "session_id": "session-001"
}
```

## Response format

Successful AI requests return the task name, generated response, model name and token usage.

## Error handling

- 422: Invalid request data
- 429: Rate limit reached
- 502: AI provider error
- 504: AI request timeout
- 500: Unexpected server error

## Conversation memory

The QA endpoint stores recent messages separately for each session ID. The memory is temporary and resets when the application restarts.
