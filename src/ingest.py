from pathlib import Path
import shutil

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data"
CHROMA_PATH = PROJECT_ROOT / "chroma_db"


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ---------------------------------------------------------
# 1. Load documents
# ---------------------------------------------------------

def load_documents():
    loader = DirectoryLoader(
        str(DATA_PATH),
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )

    documents = loader.load()

    if not documents:
        raise ValueError(
            f"No .txt documents were found in {DATA_PATH}"
        )

    return documents


# ---------------------------------------------------------
# 2. Split documents into chunks
# ---------------------------------------------------------

def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    return text_splitter.split_documents(documents)


# ---------------------------------------------------------
# 3. Create embedding model
# ---------------------------------------------------------

def get_embedding_model():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )


# ---------------------------------------------------------
# 4. Store chunks in Chroma
# ---------------------------------------------------------

def create_vector_database(chunks):
    # Rebuild the database from scratch during ingestion.
    if CHROMA_PATH.exists():
        shutil.rmtree(CHROMA_PATH)

    embeddings = get_embedding_model()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_PATH),
    )

    return vectorstore


# ---------------------------------------------------------
# Main ingestion pipeline
# ---------------------------------------------------------

def main():
    print("Loading documents...")
    documents = load_documents()
    print(f"Loaded {len(documents)} documents.")

    print("\nSplitting documents...")
    chunks = split_documents(documents)
    print(f"Created {len(chunks)} chunks.")

    print("\nCreating embeddings and storing them in Chroma...")
    vectorstore = create_vector_database(chunks)

    stored_chunks = vectorstore._collection.count()

    print(f"Stored {stored_chunks} chunks.")
    print(f"Vector database saved to: {CHROMA_PATH}")
    print("\nIngestion complete.")


if __name__ == "__main__":
    main()