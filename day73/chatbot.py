
# chatbot.py

import os
import json
import time

from datetime import datetime
from dotenv import load_dotenv
from openai import (
    OpenAI,
    APIConnectionError,
    RateLimitError,
    InternalServerError
)

from token_utils import (
    count_history_tokens,
    count_tokens,
    estimate_cost
)

# Load environment variables
load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    raise ValueError(
        "OPENAI_API_KEY not found. Check your .env file."
    )

# Configuration
MODEL_NAME = "gpt-6-luna"

SYSTEM_INSTRUCTIONS = (
    "You are a helpful AI assistant. "
    "Give clear, accurate, and concise answers."
)

MAX_HISTORY_MESSAGES = 12
MAX_RETRIES = 3

# Disable SDK retries because custom retry logic is used.
client = OpenAI(
    api_key=API_KEY,
    max_retries=0,
    timeout=60.0
)

conversation_history = []

def manage_history():
    """Keep only the latest conversation messages."""

    global conversation_history

    if len(conversation_history) > MAX_HISTORY_MESSAGES:
        conversation_history = conversation_history[
            -MAX_HISTORY_MESSAGES:
        ]

def save_history():
    """Save conversation history to JSON."""

    os.makedirs("outputs", exist_ok=True)

    data = {
        "saved_at": datetime.now().isoformat(),
        "model": MODEL_NAME,
        "messages": conversation_history
    }

    with open(
        "outputs/chat_history.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

def generate_response(user_message):
    """Generate a streaming response with retry handling."""

    global conversation_history

    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    manage_history()

    input_tokens = count_history_tokens(
        conversation_history,
        SYSTEM_INSTRUCTIONS
    )

    print("\nAI: ", end="", flush=True)

    for attempt in range(MAX_RETRIES):

        full_response = ""

        try:
            stream = client.responses.create(
                model=MODEL_NAME,
                instructions=SYSTEM_INSTRUCTIONS,
                input=conversation_history,
                stream=True
            )

            usage = None

            for event in stream:

                if event.type == "response.output_text.delta":
                    print(
                        event.delta,
                        end="",
                        flush=True
                    )
                    full_response += event.delta

                elif event.type == "response.completed":
                    usage = event.response.usage

            print()

            conversation_history.append({
                "role": "assistant",
                "content": full_response
            })

            manage_history()
            save_history()

            # Prefer actual usage reported by the API.
            if usage:
                actual_input = usage.input_tokens
                actual_output = usage.output_tokens

                cost = estimate_cost(
                    actual_input,
                    actual_output
                )

                print("\n--- Usage Details ---")
                print("Actual input tokens:", actual_input)
                print("Actual output tokens:", actual_output)
                print("Estimated cost (USD):", cost)

            else:
                output_tokens = count_tokens(full_response)

                cost = estimate_cost(
                    input_tokens,
                    output_tokens
                )

                print("\n--- Estimated Usage ---")
                print("Estimated input tokens:", input_tokens)
                print("Estimated output tokens:", output_tokens)
                print("Estimated cost (USD):", cost)

            return

        except RateLimitError as error:
            retryable = True
            print("\nRate limit reached:", error)

        except APIConnectionError as error:
            retryable = True
            print("\nConnection error:", error)

        except InternalServerError as error:
            retryable = True
            print("\nOpenAI server error:", error)

        except Exception as error:
            print("\nUnexpected error:", error)
            conversation_history.pop()
            return

        if attempt < MAX_RETRIES - 1 and retryable:
            wait_time = 2 ** attempt

            print(
                f"Retrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)

        else:
            print("Maximum retry attempts reached.")
            conversation_history.pop()
            return

def main():

    print("=" * 55)
    print("       OPENAI MULTI-TURN CHATBOT")
    print("=" * 55)

    print("Model:", MODEL_NAME)
    print("\nCommands:")
    print("  /exit  - Exit chatbot")
    print("  /reset - Reset conversation")
    print("  /save  - Save conversation")

    while True:

        user_message = input("\nYou: ").strip()

        if not user_message:
            continue

        if user_message.lower() == "/exit":
            save_history()
            print("Conversation saved. Goodbye!")
            break

        elif user_message.lower() == "/reset":
            conversation_history.clear()
            print("Conversation history cleared.")
            continue

        elif user_message.lower() == "/save":
            save_history()
            print("Conversation saved successfully.")
            continue

        generate_response(user_message)

if __name__ == "__main__":
    main()