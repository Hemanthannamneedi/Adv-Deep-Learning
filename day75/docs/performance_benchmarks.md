# Performance Benchmarks

## Objective

Measure the API response time and token usage.

## Available metrics

The `/metrics` endpoint provides:

- Total requests
- Successful requests
- Failed requests
- Average latency
- Total input tokens
- Total output tokens
- Active memory sessions

## Benchmark procedure

1. Start the FastAPI server.
2. Send multiple requests to each endpoint.
3. Record the response time.
4. Compare the average response time.
5. Review token usage through `/metrics`.

## Benchmark table

| Endpoint   | Requests tested | Average latency |
| ---------- | --------------: | --------------- |
| /summarize |  To be measured | To be measured  |
| /translate |  To be measured | To be measured  |
| /improve   |  To be measured | To be measured  |
| /qa        |  To be measured | To be measured  |

## Notes

- Results depend on internet speed, model availability, prompt length and API load.
- Record actual results after running the tests.
- The current middleware measures total request latency, not Time to First Token.
- This application uses non-streaming responses, so TTFT is not measured.

## Limitations

Conversation history is stored in application memory. For a multi-instance production deployment, use shared persistent storage such as Redis.
