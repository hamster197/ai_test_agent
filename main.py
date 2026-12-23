import os
from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_ollama import ChatOllama
from langchain_gigachat.chat_models import GigaChat
from langchain_gigachat.embeddings import GigaChatEmbeddings

from utils import new_vectorstore, get_vectorstore, get_answer


app = FastAPI()

base_url = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")
debug = os.getenv("DEBUG") == "True"


if debug==True:
    auth_key = os.getenv("GIGA_AUTH_KEY", "").strip()
    scope = os.getenv("GIGA_SCOPE", "GIGACHAT_API_PERS").strip()
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    # model = ChatOllama(model="hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M", temperature=0.7, num_ctx=8192, base_url=base_url,)
    model = GigaChat(
        credentials=auth_key,
        scope=scope,
        model="GigaChat-2",
        verify_ssl_certs=False,  # Обязательно для локальной разработки (обход проблем с РФ сертификатами)
        temperature=0.1
    )
else:
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", )
    model = ChatOllama(model="hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M", temperature=0.7, num_ctx=8192,)

@app.get("/create")
async def read_root():
    new_vectorstore(embeddings)

    return {"message": "New faiss storage created!"}


class QueryRequest(BaseModel):
    question: str
    session_id: str = "session-1"

@app.post("/")
async def ask_question(request: QueryRequest):
    vectorstore = get_vectorstore(embeddings)
    print(request.session_id)
    result = get_answer(model, vectorstore, request.question, request.session_id)

    return {
        "question": request.question, 
        "answer": result["answer"],
        "sources": result["sources"]
    }

# cache and renew fiass добавить источники(урлы)