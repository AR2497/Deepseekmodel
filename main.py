from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import os
import requests
from sentence_transformers import SentenceTransformer
import chromadb
from pathlib import Path

# For extracting text
from pdfminer.high_level import extract_text as extract_pdf_text
import docx

app = FastAPI(title="AI Medical + IT Chatbot")

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Absolute paths
UPLOAD_FOLDER = Path(r"C:\Users\Ankit\projects\AI_BOT\AI_BOT\uploaded_docs")
VECTOR_DB_FOLDER = Path(r"C:\Users\Ankit\projects\AI_BOT\AI_BOT\vector_store")
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
VECTOR_DB_FOLDER.mkdir(parents=True, exist_ok=True)

# Initialize Chroma vector DB
chroma_client = chromadb.PersistentClient(path=str(VECTOR_DB_FOLDER))
collection = chroma_client.get_or_create_collection("medical_it_docs")

# Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

@app.get("/")
def root():
    return {"message": "Backend running successfully!"}

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        # Save file as raw bytes
        save_path = UPLOAD_FOLDER / file.filename
        contents = await file.read()
        with open(save_path, "wb") as f:
            f.write(contents)

        print(f"File saved at: {save_path.resolve()}")

        # Extract text for embedding
        text_data = ""
        if file.filename.lower().endswith(".txt"):
            text_data = contents.decode("utf-8", errors="ignore")
        elif file.filename.lower().endswith(".pdf"):
            text_data = extract_pdf_text(save_path)
        elif file.filename.lower().endswith(".docx"):
            doc = docx.Document(save_path)
            text_data = "\n".join([p.text for p in doc.paragraphs])
        else:
            text_data = ""  # fallback: ignore unsupported types

        # Add to vector DB if any text extracted
        if text_data.strip():
            embedding = embedding_model.encode([text_data]).tolist()
            collection.add(documents=[text_data], embeddings=embedding, ids=[file.filename])

        return {"status": "success", "filename": file.filename, "path": str(save_path.resolve())}

    except Exception as e:
        print("Upload error:", e)
        return {"status": "error", "error": str(e)}

@app.post("/chat/stream")
async def chat_stream(message: str = Form(...)):
    query_embedding = embedding_model.encode([message]).tolist()[0]
    results = collection.query(query_embeddings=[query_embedding], n_results=3)
    context_docs = "\n\n".join(results["documents"][0]) if results["documents"] else ""
    system_prompt = (
        "You are a knowledgeable AI assistant specializing in medical training, "
        "diagnosis, and information technology. "
        "Use the following materials as references if they are relevant:\n\n"
        f"{context_docs}\n\n"
        "If the question is unrelated to these topics, answer it from general knowledge."
    )

    def event_generator():
        try:
            with requests.post(
                "http://127.0.0.1:11434/api/chat",
                json={
                    "model": "deepseek-r1:1.5b",
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": message}
                    ],
                    "stream": True
                },
                stream=True,
                timeout=300
            ) as r:
                for line in r.iter_lines():
                    if line:
                        yield f"{line.decode('utf-8')}\n"
        except Exception as e:
            yield f'{{"message":{{"role":"assistant","content":"Error: {str(e)}"}}}}\n'

    return StreamingResponse(event_generator(), media_type="text/plain")
