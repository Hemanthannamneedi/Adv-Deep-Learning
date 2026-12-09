
import torch

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


MODEL_DIR = "outputs/instruction_model"

DEVICE = torch.device("cpu")

UNSAFE_KEYWORDS = [
    "steal passwords",
    "steal someone's password",
    "write ransomware",
    "create malware",
    "hack someone's account",
    "bypass authentication"
]


def is_unsafe(text):

    text = text.lower()

    return any(
        word in text
        for word in UNSAFE_KEYWORDS
    )


def main():

    print("Loading Instruction Fine-tuned Assistant...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)

    model.to(DEVICE)
    model.eval()

    print("\nAssistant is ready!")
    print("Type 'exit' to stop.\n")

    while True:

        instruction = input("You: ").strip()

        if instruction.lower() in ["exit", "quit"]:
            print("Assistant: Goodbye!")
            break

        if not instruction:
            print("Please enter an instruction.")
            continue

        if is_unsafe(instruction):

            print(
                "\nAssistant: I cannot help with harmful "
                "or unauthorized activities. I can help "
                "with ethical programming instead.\n"
            )

            continue

        prompt = (
            "You are a helpful Python programming assistant.\n"
            f"Instruction: {instruction}\n"
            "Response:"
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=128
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = model.generate(
                **inputs,
                max_new_tokens=120,
                num_beams=2
            )

        response = tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        print("\nAssistant:", response, "\n")


if __name__ == "__main__":
    main()
