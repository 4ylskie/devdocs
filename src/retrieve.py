
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_PATH = PROJECT_ROOT / "chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_K = 5


def get_embedding_model():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def load_vector_database():
    if not CHROMA_PATH.exists():
        raise FileNotFoundError(
            "Chroma database does not exist. Run src/ingest.py first."
        )

    embeddings = get_embedding_model()

    return Chroma(
        persist_directory=str(CHROMA_PATH),
        embedding_function=embeddings,
    )


def retrieve_documents_with_scores(question, k=DEFAULT_K):
    vectorstore = load_vector_database()

    return vectorstore.similarity_search_with_score(
        question,
        k=k,
    )


def retrieve_documents(question, k=DEFAULT_K):
    results = retrieve_documents_with_scores(question, k=k)
    return [document for document, distance in results]


def main():
    question = input("Ask a question: ").strip()

    if not question:
        print("Question cannot be empty.")
        return

    results = retrieve_documents_with_scores(question)

    print(f"\nQUESTION: {question}")

    for i, (document, distance) in enumerate(results, start=1):
        source = Path(
            document.metadata.get("source", "Unknown")
        ).name

        print("\n" + "=" * 60)
        print(f"RESULT {i}")
        print(f"SOURCE: {source}")
        print(f"DISTANCE: {distance:.4f}")
        print("=" * 60)
        print(document.page_content)


if __name__ == "__main__":
    main()