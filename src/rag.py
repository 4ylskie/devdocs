import os
import re
from urllib import response

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from typer import prompt

from src.retrieve import retrieve_documents


# ---------------------------------------------------------
# Environment
# ---------------------------------------------------------

load_dotenv()


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

GEMINI_MODEL = "gemini-3.8-flash"


# ---------------------------------------------------------
# 1. Create LLM
# ---------------------------------------------------------

def get_llm():
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY was not found. "
            "Add it to your .env file."
        )

    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=api_key,
    )


# ---------------------------------------------------------
# 2. Build context from retrieved documents
# ---------------------------------------------------------

def build_context(documents):
    context_parts = []
    source_map = {}

    for i, document in enumerate(documents, start=1):
        chunk_id = f"D{i}"
        source = os.path.basename(
            document.metadata.get("source", "Unknown")
        )

        source_map[chunk_id] = source

        context_parts.append(
            f"[{chunk_id}]\n"
            f"Source: {source}\n"
            f"{document.page_content}"
        )

    return "\n\n---\n\n".join(context_parts), source_map


# ---------------------------------------------------------
# 3. Build grounded RAG prompt
# ---------------------------------------------------------

def build_prompt(question, context):
    return f"""
You are a project documentation assistant.

Answer using only the supplied project documentation.

Rules:
- Do not use outside knowledge.
- Do not invent missing information.
- Answer only when the documentation provides sufficient evidence.
- Cite supporting chunks using their exact IDs, such as [D1].
- Place citations next to the claims they support.
- Never invent citation IDs.
- If the documentation does not contain enough information,
  respond exactly:
  I don't have enough information in the project documents.

PROJECT DOCUMENTATION:
{context}

USER QUESTION:
{question}

ANSWER:
""".strip()


# ---------------------------------------------------------
# 4. Generate RAG answer
# ---------------------------------------------------------

def ask_rag(question):
    documents = retrieve_documents(question)

    if not documents:
        return {
            "answer": "I don't have enough information in the project documents.",
            "sources": [],
        }

    context, source_map = build_context(documents)
    prompt = build_prompt(question, context)

    llm = get_llm()

    try:
        response = llm.invoke(prompt)
        answer = response.text
    except Exception as e:
        print(f"Gemini API error: {e}")
        return {
            "answer": (
                "The AI service is temporarily unavailable. "
                "Please try again shortly."
            ),
            "sources": [],
        }

        
    not_enough_information = (
    "I don't have enough information in the project documents."
    in answer
    )

    if not_enough_information:
        sources = []
    else:
        cited_ids = set(re.findall(r"\[(D\d+)\]", answer))
        valid_ids = cited_ids.intersection(source_map)

        # Remove citation IDs that do not exist in the retrieved context.
        answer = re.sub(
            r"\[(D\d+)\]",
            lambda match: (
                match.group(0)
                if match.group(1) in source_map
                else ""
            ),
            answer,
        )

        sources = sorted({
            source_map[chunk_id]
            for chunk_id in valid_ids
        })

    return {"answer": answer, "sources": sources}


# ---------------------------------------------------------
# Test complete RAG pipeline
# ---------------------------------------------------------

def main():
    question = input("Ask a question: ").strip()

    if not question:
        print("Question cannot be empty.")
        return

    result = ask_rag(question)

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")

    if result["sources"]:
        for source in result["sources"]:
            print(f"- {source}")
    else:
        print("- None")


if __name__ == "__main__":
    main()