# PDF Chat - RAG Chatbot

A Streamlit chatbot that answers questions about an uploaded PDF using Retrieval-Augmented Generation (RAG), built with LangChain.

**Live demo:** https://fileaworker.streamlit.app/

## Features

- **PDF upload:** any text PDF up to 10 MB
- **RAG pipeline:** chunks the document, embeds the chunks, retrieves the most relevant ones for each question
- **LLM router:** a small routing call decides whether a question needs the document (RAG) or can be answered as plain chat
- **Conversational memory:** the last few messages are included in each prompt
- **Developer settings:** temperature, top-p and max tokens are adjustable from the sidebar
- **Source display:** an expander shows the retrieved pages, text and similarity scores behind each answer

## Tech Stack

- **Frontend:** Streamlit
- **Orchestration:** LangChain (LCEL chains)
- **PDF processing:** pdfplumber
- **Text splitting:** RecursiveCharacterTextSplitter (1000 characters, 200 overlap)
- **Embeddings:** HuggingFace `all-MiniLM-L6-v2`
- **Vector store:** FAISS (in memory, rebuilt per upload)
- **LLM:** `qwen/qwen3.8-27b` served by Groq

## How it works

1. The PDF is split into chunks, embedded and stored in FAISS.
2. For each question, the router returns `RAG` or `CHAT`.
3. On `RAG`, the top 3 chunks are retrieved and passed to the LLM as context. On `CHAT`, the question goes straight to the LLM.
4. The answer streams back to the UI.

## Setup

1. Clone the repository.
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # Linux/Mac
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Create a `.env` file with your Groq API key:
   ```
   GROQ_API_KEY=your_key_here
   ```
5. Run the app:
   ```bash
   streamlit run app.py
   ```

## Evaluation

`evaluate.py` and `test_questions.py` hold a RAGAS-based evaluation with test cases for:
- factual accuracy
- contradicting information in the document
- confusion between similar numbers
- hallucination on questions the document cannot answer

> Note: `evaluate.py` is written for an older RAGAS API and still points at NVIDIA. It needs migrating before it will run.

## Project Structure

```
├── app.py                          # Streamlit application
├── evaluate.py                     # RAGAS evaluation script
├── test_questions.py               # Test cases with ground truth
├── test_document.pdf               # Sample document for testing
├── requirements.txt                # Python dependencies
├── .github/workflows/keepalive.yml # Scheduled visit to keep the hosted app awake
└── .env                            # API keys (not committed)
```
