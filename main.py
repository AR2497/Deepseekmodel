from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import os
import requests

app = FastAPI(title="AI Document Chatbot")

# Allow frontend (React/Vite) to call backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_FOLDER = "uploaded_docs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

documents = {}

@app.get("/")
def root():
    return {"message": "Backend is running successfully!"}

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        text_data = contents.decode("utf-8", errors="ignore")
        documents[file.filename] = text_data
        with open(os.path.join(UPLOAD_FOLDER, file.filename), "w", encoding="utf-8") as f:
            f.write(text_data)
        return {"status": "success", "filename": file.filename}
    except Exception as e:
        return {"status": "error", "error": str(e)}

@app.post("/chat/stream")
async def chat_stream(message: str = Form(...)):
    context = "\n\n".join([f"{k}:\n{v}" for k, v in documents.items()])
    system_prompt = "You are an AI assistant. Answer the user's question clearly."
    if context:
        system_prompt += f"\nUse the following document(s) as reference:\n{context}"

    def event_generator():
        try:
            with requests.post(
                "http://127.0.0.1:11434/api/chat",
                json={
                    "model": "llama3.2",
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
            yield f"Error: {str(e)}\n"

    return StreamingResponse(event_generator(), media_type="text/plain")
