# Project Knowledge RAG

A document-grounded question-answering assistant built with Retrieval-Augmented Generation (RAG).

Project Knowledge RAG allows users to ask questions about **Le Miting**, a Malaysian restaurant website project, and receive answers based on its existing project documentation.

Instead of relying entirely on a language model's general knowledge, the application retrieves relevant document chunks and provides them as context to Gemini before generating an answer.

---

## Overview

This project explores how Retrieval-Augmented Generation can make project documentation easier to access and understand.

The application follows a straightforward RAG pipeline:

1. **Document ingestion** – Loads project documentation from text files.
2. **Text processing** – Splits documents into smaller chunks.
3. **Embedding generation** – Converts chunks into numerical representations using a local embedding model.
4. **Vector storage** – Stores embeddings in a persistent ChromaDB collection.
5. **Retrieval** – Finds relevant document chunks based on a user's question.
6. **Answer generation** – Sends the retrieved context to Gemini to generate a grounded response.

The assistant is designed to answer questions using the available project documentation and avoid inventing information when the documents do not provide an answer.

## Features

- **Document-based question answering** using Le Miting project documentation.
- **Local text embeddings** using Sentence Transformers.
- **Persistent vector storage** with ChromaDB.
- **Semantic document retrieval** to find relevant information.
- **Gemini-powered answer generation** using retrieved context.
- **Basic unsupported-question handling** to reduce unsupported answers.
- **API error handling** for generation failures, including temporary Gemini service errors.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangChain | RAG pipeline and component integration |
| ChromaDB | Vector database and document retrieval |
| Hugging Face Sentence Transformers | Local text embeddings |
| `all-MiniLM-L6-v2` | Embedding model |
| Google Gemini API | Answer generation |
| python-dotenv | Environment variable management |

## Project Structure

```text
project-knowledge-rag/
│
├── data/
│   ├── prd.txt
│   ├── backend.txt
│   ├── appflow.txt
│   ├── ui-ux.txt
│   └── engineering.txt
│
├── src/
│   ├── __init__.py
│   ├── ingest.py
│   ├── retrieve.py
│   └── rag.py
│
├── chroma_db/          # Generated vector database
│
├── app.py              # Application entry point
├── requirements.txt
├── .env                # API credentials
├── .gitignore
└── README.md
```

### Main Components

| File | Responsibility |
|---|---|
| `app.py` | Runs the terminal-based question-answering application. |
| `src/ingest.py` | Loads, processes, embeds, and stores project documents. |
| `src/retrieve.py` | Retrieves relevant document chunks from ChromaDB. |
| `src/rag.py` | Builds the context, constructs prompts, generates answers, and handles generation errors. |

The `chroma_db/` directory is generated during ingestion and stores the persistent vector database.

## Knowledge Base

The assistant currently uses five text documents from the Le Miting project:

| Document | Content |
|---|---|
| `prd.txt` | Product requirements and project objectives. |
| `backend.txt` | Backend structure, database-related information, and application logic. |
| `appflow.txt` | Application workflows and system processes. |
| `ui-ux.txt` | User interface, user experience, and design requirements. |
| `engineering.txt` | Technical implementation and engineering information. |

These documents form the knowledge source used by the retrieval pipeline.

## Getting Started

### Prerequisites

- Python 3.12 or a compatible Python version.
- A Google Gemini API key.
- Git (optional, for version control).

### 1. Clone the Repository

```bash
git clone <repository-url>
cd project-knowledge-rag
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Replace the placeholder with your actual Gemini API key.

**Important:** Never commit your `.env` file or expose your API key publicly.

### 5. Build the Vector Database

Run the ingestion script from the project root:

```bash
python src/ingest.py
```

This processes the documents in `data/` and creates the persistent ChromaDB database in `chroma_db/`.

Run ingestion again whenever the source documents change and the vector database needs to be updated.

### 6. Run the Application

```bash
python app.py
```

The terminal application will prompt you to enter a question about the Le Miting project.

## Example Questions

The following are examples of questions the knowledge base is intended to support:

```text
What payment gateway is used?

How are the admin routes protected?

Can customers place orders without registering?

What happens if a payment fails?

What is Rasa AI used for?
```

Questions unrelated to the project or unsupported by its documentation should receive an insufficient-information response rather than an answer based on outside knowledge.

## Current Limitations

This project is for base knowledge learning only. Its current limitations include:

- **Retrieval accuracy:** Semantic similarity does not guarantee that a retrieved chunk contains the answer.
- **Fixed retrieval count:** The retriever currently uses a fixed top-5 retrieval setting.
- **Source attribution:** Retrieved source files do not necessarily all support the generated answer. More reliable chunk-level citation validation remains under development and requires further testing.
- **External API dependency:** Answer generation depends on Gemini API availability. Temporary service errors, such as HTTP 503, can prevent responses from being generated.
- **Documentation dependency:** Answer quality depends on the completeness, accuracy, and organization of the documents in the knowledge base.

The application should be considered a learning project and prototype, not a production-ready knowledge management system.

## Project Goals

This project focuses on understanding and implementing the fundamentals of Retrieval-Augmented Generation:

- Document loading and preprocessing.
- Text chunking and embedding generation.
- Vector database storage.
- Semantic similarity search.
- Context construction.
- Grounded LLM responses.
- Handling unsupported questions and API failures.
