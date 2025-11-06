# app.py
import os
import uuid
import json
from datetime import datetime
from typing import Optional
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, FileResponse
from dotenv import load_dotenv
from fpdf import FPDF

# LangChain imports
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

# -------------------------
# Load environment variables
# -------------------------
load_dotenv()
dotenv_path = os.path.join(os.getcwd(), "..", ".env")
load_dotenv(dotenv_path=dotenv_path)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
FAISS_DIR = os.getenv("FAISS_DIR", "./faiss_store")
TEMP_DIR = os.getenv("TEMP_DIR", "./tmp")

os.makedirs(FAISS_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

app = FastAPI(title="AutoCriticAgent (Groq + FAISS + Reports)")

# -------------------------
# Initialize LLM & Embeddings
# -------------------------
llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0.2, groq_api_key=GROQ_API_KEY)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# -------------------------
# Helper functions
# -------------------------
def save_upload_tempfile(upload: UploadFile, user_id: str) -> str:
    suffix = ".pdf" if upload.filename.lower().endswith(".pdf") else ""
    filename = f"{user_id}_{uuid.uuid4().hex}{suffix}"
    path = os.path.join(TEMP_DIR, filename)
    with open(path, "wb") as f:
        f.write(upload.file.read())
    return path


def load_and_split_pdf(path: str):
    loader = PyPDFLoader(path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(docs)


def get_faiss_index_path(user_id: str):
    index_path = os.path.join(FAISS_DIR, f"user_{user_id}")
    os.makedirs(index_path, exist_ok=True)
    return index_path


def log_user_history(user_id: str, data: dict):
    """Save chat or analysis history to file."""
    history_file = os.path.join(get_faiss_index_path(user_id), "history.json")
    log_entry = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "data": data}
    if os.path.exists(history_file):
        with open(history_file, "r+", encoding="utf-8") as f:
            existing = json.load(f)
            existing.append(log_entry)
            f.seek(0)
            json.dump(existing, f, indent=2)
    else:
        with open(history_file, "w", encoding="utf-8") as f:
            json.dump([log_entry], f, indent=2)


# -------------------------
# Core Functions
# -------------------------
def store_embeddings(user_id: str, docs):
    index_path = get_faiss_index_path(user_id)
    if os.path.exists(os.path.join(index_path, "index.faiss")):
        db = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
        db.add_documents(docs)
    else:
        db = FAISS.from_documents(docs, embeddings)
    db.save_local(index_path)
    return f"Stored {len(docs)} chunks for user {user_id}."


def retrieve_answer(user_id: str, query: str):
    index_path = get_faiss_index_path(user_id)
    if not os.path.exists(os.path.join(index_path, "index.faiss")):
        return "❗No PDF found. Please upload a document first."
    db = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    retriever = db.as_retriever(search_kwargs={"k": 4})
    qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
    return qa.run(query)


def critique_preview(path: str, persona: str):
    docs = load_and_split_pdf(path)
    preview_text = "\n\n".join([d.page_content for d in docs[:3]])
    prompt = f"""
You are acting as a {persona}. Critique this document section and return JSON with:
- strengths (3 points)
- weaknesses (3 points)
- suggestions (3 actionable tips)
- readability_score (1–10)

Document Excerpt:
{preview_text}
"""
    result = llm.invoke(prompt)
    return result.content if hasattr(result, "content") else str(result)


def evaluate_document_quality(path: str):
    docs = load_and_split_pdf(path)
    text = "\n\n".join([d.page_content for d in docs[:4]])
    prompt = f"""
Evaluate this document's quality. Return JSON with:
- clarity (1–10)
- structure (1–10)
- depth_of_content (1–10)
- overall_score (average)
- comments (3 bullet points)

Text:
{text}
"""
    result = llm.invoke(prompt)
    return result.content if hasattr(result, "content") else str(result)


def suggest_document_improvements(path: str):
    docs = load_and_split_pdf(path)
    text = "\n\n".join([d.page_content for d in docs[:4]])
    prompt = f"""
You are an expert improvement advisor. Provide JSON with:
- improvements (list of 5 short suggestions)
- overall_comment (2 sentences)
- estimated_new_score (1–10)

Text:
{text}
"""
    result = llm.invoke(prompt)
    return result.content if hasattr(result, "content") else str(result)


def generate_report(path: str, mode: str):
    docs = load_and_split_pdf(path)
    preview_text = "\n\n".join([d.page_content for d in docs[:3]])

    prompt = ""
    if mode == "concise":
        prompt = f"Summarize the document in 3-4 short sentences:\n{preview_text}"
    elif mode == "insights":
        prompt = f"List 5 key insights from this document:\n{preview_text}"
    else:
        prompt = f"Write a short summary (150 words):\n{preview_text}"

    result = llm.invoke(prompt)
    return result.content if hasattr(result, "content") else str(result)


def generate_pdf_report(user_id: str, critique, evaluation, improvements):
    """Create a PDF report summarizing the analysis."""
    pdf_path = os.path.join(get_faiss_index_path(user_id), f"report_{uuid.uuid4().hex}.pdf")
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    pdf.multi_cell(0, 10, "AutoCriticAgent Document Report", align="C")
    pdf.ln(10)

    pdf.multi_cell(0, 8, "Critique:")
    pdf.multi_cell(0, 8, critique)
    pdf.ln(5)

    pdf.multi_cell(0, 8, "Evaluation:")
    pdf.multi_cell(0, 8, evaluation)
    pdf.ln(5)

    pdf.multi_cell(0, 8, "Improvements:")
    pdf.multi_cell(0, 8, improvements)
    pdf.output(pdf_path)
    return pdf_path


# -------------------------
# FastAPI Endpoints
# -------------------------
@app.post("/process_pdf")
async def process_pdf(
    user_id: str = Form(...),
    file: UploadFile = File(...),
    mode: Optional[str] = Form("summary"),
    persona: Optional[str] = Form("editor")
):
    """Upload a PDF, analyze, score, suggest improvements, and save report."""
    if not file.filename.lower().endswith(".pdf"):
        return JSONResponse({"error": "Please upload a PDF file."}, status_code=400)

    path = save_upload_tempfile(file, user_id)

    try:
        docs = load_and_split_pdf(path)
        store_result = store_embeddings(user_id, docs)

        critique_result = critique_preview(path, persona)
        quality_result = evaluate_document_quality(path)
        improvement_result = suggest_document_improvements(path)
        report_text = generate_report(path, mode)

        pdf_path = generate_pdf_report(user_id, critique_result, quality_result, improvement_result)
        log_user_history(user_id, {
            "type": "analysis",
            "persona": persona,
            "mode": mode,
            "critique": critique_result,
            "evaluation": quality_result,
            "improvements": improvement_result,
            "report_summary": report_text
        })

        os.remove(path)

        return {
            "reply": "✅ PDF analyzed successfully.",
            "persona": persona,
            "mode": mode,
            "critique": critique_result,
            "evaluation": quality_result,
            "improvements": improvement_result,
            "summary_report": report_text,
            "pdf_report_path": pdf_path,
            "store_status": store_result
        }

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/chat_pdf")
async def chat_pdf(user_id: str = Form(...), query: str = Form(...)):
    if not query.strip():
        return JSONResponse({"error": "Query cannot be empty."}, status_code=400)
    try:
        answer = retrieve_answer(user_id, query)
        log_user_history(user_id, {"type": "chat", "query": query, "answer": answer})
        return {"answer": answer}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/get_history/{user_id}")
def get_history(user_id: str):
    """Fetch user analysis/chat history."""
    history_file = os.path.join(get_faiss_index_path(user_id), "history.json")
    if not os.path.exists(history_file):
        return {"message": "No history found for this user."}
    with open(history_file, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/")
def root():
    return {"message": "🚀 AutoCriticAgent (Groq + FAISS + History + Reports) is running!"}
