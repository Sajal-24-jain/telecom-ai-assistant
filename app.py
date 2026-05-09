from fastapi import FastAPI, UploadFile, File
import ollama
from pypdf import PdfReader
import os
from ingest import chunk_text
from ingest import chunk_text, store_embeddings
from rag import ask_question

app = FastAPI()

UPLOAD_DIR = "uploads"

# Create uploads folder automatically
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.get("/")
def home():
    return {
        "message": "Telecom AI Assistant Backend Running"
    }


@app.post("/chat")
def chat(question: str):

    response = ask_question(question)

    return response


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    file_path = os.path.join(UPLOAD_DIR, file.filename)

    # Save uploaded file
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)

    # Read PDF
    reader = PdfReader(file_path)

    text = ""

    for page in reader.pages:
        text += page.extract_text()

    chunks = chunk_text(text)

    store_embeddings(chunks)

    return {
    "message": "PDF processed successfully",
    "total_chunks": len(chunks)
 }