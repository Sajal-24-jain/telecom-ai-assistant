from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
import ollama


def ask_question(question):

    # Load embedding model
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    # Load vector database
    vector_store = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )

    # Retrieve relevant chunks
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    docs = retriever.invoke(question)

    # Combine retrieved chunks
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a Telecom Support AI Assistant.

Rules:
1. Answer ONLY from the provided context.
2. If answer is not available, say:
   "Information not found in uploaded documents."
3. Keep answers clear and professional.
4. Explain telecom concepts in simple language.

Context:
{context}

Question:
{question}
"""

    # Send to Ollama
    response = ollama.chat(
        model="mistral",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return {
        "answer": response["message"]["content"]
    }