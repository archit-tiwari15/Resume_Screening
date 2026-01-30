import streamlit as st
import faiss
import requests
import numpy as np
import json
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import os

load_dotenv()  # loads .env variables into environment
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found. Please check your .env file.")


GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL_NAME = "llama-3.3-70b-versatile"



@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


embedder = load_embedder()




def extract_text(file):
    reader = PdfReader(file)
    return " ".join([p.extract_text() for p in reader.pages if p.extract_text()])


def get_chunks(text, size=700, overlap=100):
    chunks = []
    for i in range(0, len(text), size - overlap):
        chunks.append(text[i: i + size])
    return chunks


def build_vector_store(chunks):
    embeddings = embedder.encode(chunks, convert_to_numpy=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings.astype("float32"))
    return index


def retrieve_best_chunks(index, query, chunks, k=3):
    query_vec = embedder.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_vec.astype("float32"), k)
    return [chunks[i] for i in indices[0] if i != -1]


def groq_generate(job_desc, context_chunks):
    context_text = "\n\n".join(context_chunks)

    prompt = f"""
    Job Description: {job_desc}
    Relevant Resume Parts: {context_text}

    Evaluate if the candidate matches the job description. 
    Return ONLY a valid JSON object with keys: 'score' (out of 100), 'matches', and 'gaps'.
    """

    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "response_format": {"type": "json_object"}
    }
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }


    response = requests.post(GROQ_API_URL, json=payload, headers=headers)

    if response.status_code != 200:
        st.error(f"API Error {response.status_code}: {response.text}")
        return {"error": "API failed"}

    res_json = response.json()

    if "choices" in res_json:

        return json.loads(res_json["choices"][0]["message"]["content"])
    else:
        return {"error": "Invalid response format"}



st.set_page_config(page_title="Groq Resume RAG", layout="wide")
st.title("🚀 AI Resume Screener (Groq + RAG)")

jd = st.text_area("Paste Job Description", height=150)
files = st.file_uploader("Upload Resumes (PDF)", type="pdf", accept_multiple_files=True)

if st.button("Run Screening"):
    if not jd or not files:
        st.warning("Please provide both a job description and at least one resume.")
    else:
        for file in files:
            with st.expander(f"Results for {file.name}", expanded=True):
                with st.spinner("Analyzing..."):

                    raw_text = extract_text(file)
                    chunks = get_chunks(raw_text)


                    vector_db = build_vector_store(chunks)
                    relevant_context = retrieve_best_chunks(vector_db, jd, chunks)

                    result = groq_generate(jd, relevant_context)
                    st.json(result)
