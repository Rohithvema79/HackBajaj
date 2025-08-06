import os
import tempfile
import requests

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl
from typing import List
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma  # ✅ Use Chroma
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.chains import RetrievalQA

# Load environment variables
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in environment")

# Initialize the LLM and Embeddings
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0.2,
    google_api_key=GOOGLE_API_KEY
)
embedding = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=GOOGLE_API_KEY
)

# Initialize FastAPI app
app = FastAPI()

# Allow CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request model
class QARequest(BaseModel):
    documents: HttpUrl
    questions: List[str]

# Response model
class QAResponse(BaseModel):
    answers: List[str]

# Download the PDF from a URL and return local file path
def download_pdf(url: str) -> str:
    response = requests.get(url)
    if response.status_code != 200:
        raise HTTPException(status_code=400, detail="Failed to download PDF.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(response.content)
        return tmp_file.name

# Generate answers using RAG pipeline
def generate_answers(pdf_path: str, questions: List[str]) -> List[str]:
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)

    # ✅ Create Chroma vector store (in-memory)
    db = Chroma.from_documents(documents=chunks, embedding=embedding)

    retriever = db.as_retriever(search_kwargs={"k": 5})

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=False,
        chain_type="stuff"
    )

    results = []
    for question in questions:
        try:
            answer = qa_chain.run(question)
            results.append(answer.strip())
        except Exception as e:
            results.append(f"Error processing question: {str(e)}")
    return results

# API endpoint
@app.post("/api/v1/hackrx/run", response_model=QAResponse)
def run_submission(request: QARequest):
    pdf_path = None
    try:
        # 1. Download the PDF
        pdf_path = download_pdf(request.documents)

        # 2. Generate answers using RAG pipeline
        answers = generate_answers(pdf_path, request.questions)

        # 3. Return structured response
        return {"answers": answers}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        # Always remove the temp file
        if pdf_path and os.path.exists(pdf_path):
            os.remove(pdf_path)
