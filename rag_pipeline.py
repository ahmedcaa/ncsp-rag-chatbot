# rag_pipeline.py (NATIVE GROQ CLIENT OPTIMIZED & CLOUD COMPATIBLE)
import os
import time
from groq import Groq # <-- Using the native Groq client
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Changed OllamaEmbeddings to a cloud-compatible local model
from langchain_community.embeddings import SentenceTransformerEmbeddings 
from langchain_core.prompts import PromptTemplate
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder # Used for Reranker
from dotenv import load_dotenv

# Load environment variables from .env file FIRST
load_dotenv() 
# ---------------- CONFIG ----------------
DOCUMENT_FILE = "National CS policy.pdf"
PERSIST_DIRECTORY = "./ncsp_vector_db"

# LLM for FINAL ANSWER GENERATION (Groq API)
GROQ_MODEL = "llama-3.1-8b-instant"
GROQ_TEMPERATURE = 1.0
LLM_MAX_TOKENS = 500

# CHANGED: Using SentenceTransformer model for cloud compatibility (no Ollama required)
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2" 

RETRIEVER_TOP_K = 10
RERANK_TOP_K = 4

### OPTIMIZATION: Reranking toggle
USE_RERANKING = True # False is fastest!

# ---------------- API KEY SETUP ----------------
# !!! CRITICAL FOR PUBLIC HOSTING: Relying ONLY on environment variable GROQ_API_KEY !!!
# The Groq() client will look for the GROQ_API_KEY environment variable.
# Ensure you DO NOT hardcode your key here. 
# The commented-out line below is for local testing fallback only, not for production code:
# os.environ["GROQ_API_KEY"] = "gsk_..."
# ---------------------------------------------------

# ---------------- GLOBAL PRELOADED MODELS ----------------
# Initializing the native Groq client once
print("Initializing Groq Client (one-time)...")
try:
    GLOBAL_LLM = Groq() # <-- Initialized native client
except Exception as e:
    # This will catch errors if GROQ_API_KEY is missing or invalid
    print(f"Error initializing Groq client. Check GROQ_API_KEY: {e}")
    GLOBAL_LLM = None 

### OPTIMIZATION: Load CrossEncoder reranker ONCE
print("Loading CrossEncoder reranker (one-time)...")
# This model is also downloaded by sentence_transformers and runs locally
GLOBAL_RERANKER = CrossEncoder("BAAI/bge-reranker-base")


# ---------------- PROMPT ----------------
# The context will be inserted into the system message for the Groq API call.
SYSTEM_PROMPT_TEMPLATE = """
You are an expert assistant for the NATIONAL CYBER SECURITY POLICY (NCSP) 2021.
Answer the user's question using ONLY the information from the retrieved context below.

INSTRUCTIONS:
- Provide ONE short, direct sentence or two.
- Summarize using the context.
- If answer is not present: "The information is not available in the National Cyber Security Policy 2021."
- Do NOT add external knowledge.

CONTEXT:
{context}
"""
# The user's question will be the user message.
USER_PROMPT_TEMPLATE = "QUESTION: {question}\n\nClear answer:"


# ---------------- 1. PDF load + chunk ----------------
def load_and_chunk_pdf(pdf_path):
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"{pdf_path} not found!")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(pages)
    return chunks

# --- New Helper Function for Embeddings ---
def get_embeddings_function():
    """Initializes the cloud-compatible Sentence Transformer embeddings."""
    return SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL_NAME)

# ---------------- 2. Vector DB ----------------
def build_vector_db(chunks):
    # Using the cloud-compatible Sentence Transformer Embeddings
    embeddings = get_embeddings_function()
    vectordb = Chroma.from_documents(
        chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIRECTORY
    )
    print("Vector DB created and saved successfully.")
    return vectordb

def load_or_build_vector_db():
    embeddings = get_embeddings_function()
    if os.path.exists(PERSIST_DIRECTORY):
        vectordb = Chroma(
            persist_directory=PERSIST_DIRECTORY,
            embedding_function=embeddings
        )
        print("Loaded existing vector DB.")
    else:
        print("Vector DB not found. Building new DB...")
        # Check if PDF exists before attempting to load/chunk
        if not os.path.exists(DOCUMENT_FILE):
             raise FileNotFoundError(f"Source document '{DOCUMENT_FILE}' not found. Cannot build database.")
        chunks = load_and_chunk_pdf(DOCUMENT_FILE)
        vectordb = build_vector_db(chunks)
    return vectordb

# ---------------- 3. Retrieval ----------------
def retrieve_initial(query, vectordb, top_k=RETRIEVER_TOP_K):
    return vectordb.similarity_search(query, k=top_k)

# ---------------- 4. Reranking ----------------
def rerank_results(query, retrieved_docs, top_k=RERANK_TOP_K):
    if not USE_RERANKING:
        return retrieved_docs[:top_k]

    pairs = [[query, doc.page_content] for doc in retrieved_docs]
    scores = GLOBAL_RERANKER.predict(pairs)
    ranked = sorted(zip(scores, retrieved_docs), key=lambda x: x[0], reverse=True)
    return [doc for score, doc in ranked[:top_k]]

# ---------------- 5. LLM answer ----------------
def generate_answer(query, reranked_docs):
    if GLOBAL_LLM is None:
        # Raise a more specific error for the Streamlit front-end
        raise ConnectionError("Groq client failed to initialize. Please check the GROQ_API_KEY secret.")

    context = "\n\n---\n\n".join([doc.page_content for doc in reranked_docs])

    # 1. Construct the system prompt with context
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)

    # 2. Construct the user prompt with the question
    user_prompt = USER_PROMPT_TEMPLATE.format(question=query)

    # 3. Create the messages array for the Groq API call
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    # 4. Make the native Groq API call
    completion = GLOBAL_LLM.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=GROQ_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
        stream=False 
    )

    # Extract the response text
    answer_text = completion.choices[0].message.content

    ### OPTIMIZATION: Simpler cleanup
    answer = answer_text.replace("\n", " ").strip()

    # Enforce short answer rule
    if len(answer.split(". ")) > 2:
        # Join the first two sentences and ensure it ends with a period.
        # This handles cases where the model generates too much text despite instructions
        temp_sentences = answer.split(". ")
        answer = ". ".join(temp_sentences[:2])
        if not answer.endswith('.'):
             answer += '.'

    return answer

# ---------------- 6. Main pipeline ----------------
def answer_question(query, vectordb):
    retrieved = retrieve_initial(query, vectordb)
    reranked = rerank_results(query, retrieved)
    return generate_answer(query, reranked)

# ---------------- 7. CLI interactive ----------------
if __name__ == "__main__":
    if not os.getenv("GROQ_API_KEY"):
         print("!!! WARNING: GROQ_API_KEY environment variable is not set. API calls may fail !!!")

    # Exit early if the client failed to initialize due to missing key
    if GLOBAL_LLM is None:
        exit(1)

    try:
        vectordb = load_or_build_vector_db()
    except FileNotFoundError as e:
        print(f"CRITICAL ERROR: {e}")
        exit(1)
        
    print("\nPolicyBot CLI ready! Type 'exit' to quit.")

    while True:
        q = input("👤 Your Question: ").strip()
        if q.lower() in ["exit","quit"]:
            break

        if not q:
            print("Please enter a question.")
            continue

        try:
            start = time.time()
            ans = answer_question(q, vectordb)
            end = time.time()

            print("\n🤖 Answer:\n", ans)
            print(f"(Response time: {end-start:.2f}s)")
            print("-------------------------------")
        except Exception as e:
            print(f"Error during RAG pipeline execution: {e}")
