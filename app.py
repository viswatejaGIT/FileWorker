import streamlit as st
import pdfplumber
from dotenv import load_dotenv
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


load_dotenv()


GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.warning("API key issue")
    st.stop()

def extract_and_chunk(uploaded_file):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    all_chunks = []
    all_metadatas = []

    with pdfplumber.open(uploaded_file) as pdf:
        for i, page in enumerate(pdf.pages):
            page_text = page.extract_text()
            if page_text:
                page_chunks = splitter.split_text(page_text)
                for chunk in page_chunks:
                    all_chunks.append(chunk)
                    all_metadatas.append({"page": i+1})

    if not all_chunks:
        return None
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(all_chunks, embeddings, metadatas=all_metadatas)
    return vector_store


def format_docs(docs):
    """Helper to format retrieved documents"""
    return "\n---\n".join(doc.page_content for doc in docs)

# routing function
def route(question, doc_name):
    route_llm = ChatGroq(
        model="qwen/qwen3.8-27b",
        api_key=GROQ_API_KEY,
        temperature= 0
    )

    router_prompt = ChatPromptTemplate.from_template(
        """You are a router. A user has uploaded a document about {doc_name}.
        Given the question below, decide if it needs the document to answer or not.
        Question: {question}
        Reply with only one word: "RAG" or "CHAT"
        """
    )

    chain = router_prompt | route_llm | StrOutputParser()

    result = chain.invoke({"question": question, "doc_name": doc_name})

    if "RAG" in result.upper():
        return "RAG"
    return "CHAT"


def processing(question, style):
    doc_name = st.session_state.get("name","")
    llm = ChatGroq(
        model="qwen/qwen3.8-27b",
        api_key=GROQ_API_KEY,
        temperature= style["temperature"],
        model_kwargs = {"top_p":style["top_p"]},
        max_tokens = style["max_tokens"]
    )
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    # Build chat history string
    chat_history = "\n".join([f"{m['role']}: {m['content']}" for m in st.session_state["messages"][-6:]])

    try:
        route_result = route(question,doc_name)
        if route_result == 'RAG' and "vector_store" in st.session_state:
            # RAG chain
            retriever = st.session_state["vector_store"].as_retriever(search_kwargs={"k": 3})

            rag_prompt = ChatPromptTemplate.from_template(
                """You are a helpful assistant. Answer the question based ONLY on the following context.
            If the answer is not in the context, say "I don't have enough information".

            Context:
            {context}

            Chat History:
            {chat_history}

            Question: {question}"""
            )

            chain = (
                {
                    "context": retriever | format_docs,
                    "question": RunnablePassthrough(),
                    "chat_history": lambda _: chat_history,
                }
                | rag_prompt
                | llm
                | StrOutputParser()
            )
        else:
            # Simple chat chain (no RAG)
            chat_prompt = ChatPromptTemplate.from_template(
                """You are a helpful assistant.

            Chat History:
            {chat_history}

            Question: {question}"""
            )
            
            chain = (
                {
                    "question": RunnablePassthrough(),
                    "chat_history": lambda _: chat_history,
                }
                | chat_prompt
                | llm
                | StrOutputParser()
            )

        # Stream the response
        with st.chat_message("assistant"):
            full_response = ""
            placeholder = st.empty()
            for chunk in chain.stream(question):
                full_response += chunk
                placeholder.markdown(full_response)

        st.session_state["messages"].append({"role": "assistant", "content": full_response})

        # Show sources (for RAG)
        if route_result == 'RAG' and "vector_store" in st.session_state:
            docs = st.session_state["vector_store"].similarity_search_with_score(question, k=3)
            with st.expander("Show sources"):
                for doc, score in docs:
                    st.write(f"**Page {doc.metadata['page']}** (score: {score:.3f})")
                    st.write(doc.page_content)
                    st.write("---")

    except Exception as e:
        st.warning(f"Could not process your question: {e}")

        


if __name__ == "__main__":
    
    st.title("chat with AI")

    uploaded_file = st.sidebar.file_uploader("upload a PDF", type="pdf")
    if uploaded_file:
        if  uploaded_file.size > 10 * 1024 * 1024:
            st.warning("please upload a file which is less then 10mb")
            st.stop()

    

    with st.sidebar.expander("Developer Settings"):
        top_p = st.slider("Top P", min_value=0.0, max_value=1.0, value=0.9, step=0.05)
        max_tokens = st.slider("Max Tokens", min_value=100, max_value=4000, value=1024, step=100)
        temperature = st.slider("Temperature", min_value=0.0, max_value=2.0, value=0.0, step=0.05)
    style = {"temperature": temperature, "top_p": top_p, "max_tokens": max_tokens}


    
    if uploaded_file:
        if uploaded_file.name !=st.session_state.get("name"):
            if "vector_store" in st.session_state:
                del st.session_state["vector_store"]
            st.session_state["name"] = uploaded_file.name
        
        if "vector_store" not in st.session_state:
            vector_store = extract_and_chunk(uploaded_file)
            if vector_store is None:
                st.warning("please input text")
                st.stop()
            st.session_state["vector_store"] = vector_store
    
    question = st.chat_input("ask a question about the pdf")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    
    if question:
        processing(question,style)