# Day 73 – LLM API Integration

## 1. Objective

The objective of this assignment is to integrate a commercial Large Language Model API and develop a conversational chatbot that maintains context across multiple interactions.

## 2. API Integration

Integrated the OpenAI API using the official Python SDK and the Responses API.

Configured the API key securely using environment variables and a `.env` file.

## 3. Multi-turn Conversation

Implemented conversation history using a Python list of dictionaries containing user and assistant messages.

The conversation history is passed with each API request to maintain context.

## 4. Streaming Responses

Implemented streaming to display generated text incrementally instead of waiting for the complete response.

## 5. Token Counting and Cost Estimation

Used the tiktoken library to estimate input and output token counts.

Implemented a cost estimation function using the model's input and output token rates.

Also used the API response usage information when available for actual token counts.

## 6. Error Handling and Retry Logic

Implemented retry handling for:

- Rate limit errors
- Network connection errors
- Server errors

Used exponential backoff with a maximum of three attempts.

## 7. Conversation History Management

Implemented:

- Saving conversation history as JSON
- Resetting conversation history
- Retaining the latest 12 messages

## 8. Technologies Used

- Python
- OpenAI Python SDK
- OpenAI Responses API
- tiktoken
- python-dotenv
- Anthropic Python SDK (optional study)

## 9. Conclusion

This project provided practical experience with commercial LLM API integration. I learned how to manage conversation context, stream responses, estimate token usage and API costs, and handle common API errors.
