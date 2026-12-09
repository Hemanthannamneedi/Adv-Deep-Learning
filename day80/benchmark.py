
import time
import json

from app.model import DomainAssistant


def main():

    print("Loading model for benchmarking...")

    model = DomainAssistant()

    test_prompts = [
        "What is Python?",
        "Explain Python lists.",
        "What is object-oriented programming?",
        "Explain FastAPI.",
        "What is a REST API?"
    ]

    results = []

    print("\nStarting benchmark...\n")

    for prompt in test_prompts:

        start = time.perf_counter()

        response = model.generate(prompt)

        elapsed = time.perf_counter() - start

        latency_ms = elapsed * 1000

        # Approximate generated word count
        word_count = len(response.split())

        # Approximate throughput in words per second
        throughput = (
            word_count / elapsed
            if elapsed > 0 else 0
        )

        result = {
            "prompt": prompt,
            "response": response,
            "latency_ms": round(latency_ms, 2),
            "output_words": word_count,
            "words_per_second": round(throughput, 2)
        }

        results.append(result)

        print("Prompt:", prompt)
        print("Latency:", round(latency_ms, 2), "ms")
        print("Output words:", word_count)
        print("Words/sec:", round(throughput, 2))
        print("-" * 40)

    latencies = [
        item["latency_ms"]
        for item in results
    ]

    summary = {
        "total_requests": len(results),
        "average_latency_ms": round(
            sum(latencies) / len(latencies), 2
        ),
        "maximum_latency_ms": max(latencies),
        "minimum_latency_ms": min(latencies)
    }

    report = {
        "summary": summary,
        "results": results
    }

    with open(
        "benchmark_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nBenchmark Summary:")
    print(json.dumps(summary, indent=4))

    print("\nBenchmark report saved!")


if __name__ == "__main__":
    main()
