from src.rag import ask_rag


def main():
    print("=" * 60)
    print("PROJECT KNOWLEDGE RAG")
    print("=" * 60)
    print("Ask questions about the project documentation.")
    print("Type 'exit' or 'quit' to stop.")

    while True:
        print()
        question = input("You: ").strip()

        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            result = ask_rag(question)

            print("\nAssistant:")
            print(result["answer"])

            print("\nSources:")
            if result["sources"]:
                for source in result["sources"]:
                    print(f"- {source}")
            else:
                print("- None")

        except Exception as error:
            print(f"\nError: {error}")


if __name__ == "__main__":
    main()