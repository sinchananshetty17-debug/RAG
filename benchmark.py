import time

from services.rag import RAGSystem


def benchmark():

    question = input(
        "Enter the question for benchmarking: "
    )

    rag = RAGSystem()

    start_time = time.perf_counter()

    result = rag.ask(question)

    end_time = time.perf_counter()

    total_time = end_time - start_time

    print("\n===================================")
    print("RAG BENCHMARK")
    print("===================================")

    print("Question:")
    print(question)

    print("\nAnswer:")
    print(result["answer"])

    print(
        f"\nResponse time: "
        f"{total_time:.3f} seconds"
    )

    print("===================================")


if __name__ == "__main__":
    benchmark()