# app.py - Streamlit Chatbot Interface (Minor updates for cloud robustness)
import streamlit as st
import time
# Import the components from the updated rag_pipeline.py
from rag_pipeline import load_or_build_vector_db, answer_question, DOCUMENT_FILE

# --- 1. SET UP THE RAG CORE ---

# Use Streamlit's caching mechanism. This decorator ensures the heavy lifting 
# (loading/building the vector DB and embedding models) happens only once.
@st.cache_resource(show_spinner="Loading Cyber Policy Database...")
def setup_rag_bot():
    """Loads the vector database and necessary components once."""
    try:
        # Load or build the Vector DB using the logic from rag_pipeline.py
        vectordb = load_or_build_vector_db()
        return vectordb
    except FileNotFoundError as e:
        # Catch specific file errors for better feedback
        st.error(f"Error: Required file not found. Ensure '{DOCUMENT_FILE}' is in your GitHub repository.")
        st.stop()
    except ConnectionError as e:
        # Catch the connection error raised in rag_pipeline.py for Groq API Key
        st.error(f"Initialization Failed: {e}. Please check your Groq API Key secret.")
        st.stop() 
    except Exception as e:
        st.error(f"An unexpected error occurred during RAG component loading: {e}")
        st.stop() # Stop the app if initialization fails.

# --- 2. STREAMLIT UI SETUP ---

st.set_page_config(
    page_title=f"NCSP {DOCUMENT_FILE.split('.')[0]} Chatbot (Groq-RAG)",
    layout="centered"
)
st.title("📄 NCSP Policy RAG Chatbot (Groq-Powered)")
st.caption("🚀 Ask questions about the National CS Policy. Responses powered by Groq's fast LLM, running with Sentence Transformers and Reranking.")

# Initialize chat history in Streamlit's session state
if "messages" not in st.session_state:
    # Initial greeting
    st.session_state.messages = [
        {"role": "assistant", "content": f"Hello! I am an expert on the **{DOCUMENT_FILE.split('.')[0]}**. How can I help you today?"}
    ]

# --- 3. LOAD COMPONENTS (CACHED) ---
# Load the vector DB once at the start
vectordb = setup_rag_bot()
# Optional: Clear the spinner immediately after successful load
st.success("Database Loaded. PolicyBot ready to answer!")
time.sleep(1) # Wait briefly
st.empty() # Clear the status message

# --- 4. DISPLAY CHAT HISTORY ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- 5. HANDLE USER INPUT ---

if prompt := st.chat_input("Ask a question about the policy..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Display user message in chat container
    with st.chat_message("user"):
        st.markdown(prompt)

    # Display assistant response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""

        # Call your RAG core logic
        start_time = time.time()
        
        try:
            # We call the main logic function from rag_pipeline.py
            response = answer_question(prompt, vectordb)
            end_time = time.time()

            # Simulate typing effect for better user experience
            # NOTE: For fast Groq responses, the time.sleep(0.01) may feel slow.
            # You might remove the typing loop for maximum speed.
            for chunk in response.split():
                full_response += chunk + " "
                time.sleep(0.005) # Reduced sleep time for faster feel
                message_placeholder.markdown(full_response + "▌")

            message_placeholder.markdown(full_response)

            # Add a footer showing the speed and RAG parameters
            st.caption(f"Time: {end_time - start_time:.2f}s | Groq Model: Llama-3.1 | RAG Parameters: k=10, Rerank=4")

        except Exception as e:
            # Catch any runtime errors during the RAG pipeline execution
            error_msg = f"An error occurred while fetching the answer: {e}"
            message_placeholder.error(error_msg)
            full_response = error_msg

    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": full_response})
