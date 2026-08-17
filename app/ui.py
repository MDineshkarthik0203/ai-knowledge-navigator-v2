import os
import tempfile
import streamlit as st

from langchain_mistralai import ChatMistralAI
from langchain_core.messages import HumanMessage, AIMessage

from config import mistral_api_key

from rag.documents import load_pdf
from rag.splitter import split_documents
from rag.embeddings import get_embeddings
from rag.retriever import (
    create_vectorstore,
    create_retriever
)
from rag.chains import create_rag_chain


# --------------------------------
# Page configuration
# --------------------------------

st.set_page_config(
    page_title="AI Knowledge Navigator",
    page_icon="📚"
)


st.title("📚 AI Knowledge Navigator")

st.write(
    "Upload a PDF and ask questions based on its content."
)


# --------------------------------
# PDF Upload
# --------------------------------

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


# Process PDF


if uploaded_file is not None:

    st.success(
        f"Uploaded: {uploaded_file.name}"
    )

    # Save uploaded PDF temporarily

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as temp_file:

        temp_file.write(
            uploaded_file.getbuffer()
        )

        pdf_path = temp_file.name


    # Load PDF


    with st.spinner("Reading PDF..."):

        documents = load_pdf(pdf_path)


    # Split PDF-

    with st.spinner("Splitting document..."):

        chunks = split_documents(documents)


    # Create embeddings
    with st.spinner("Creating embeddings..."):

        embeddings = get_embeddings()


    # Create vector store


    with st.spinner("Creating knowledge base..."):

        vectorstore = create_vectorstore(
            chunks,
            embeddings
        )


    # Create retriever


    retriever = create_retriever(
        vectorstore,
    )


    # Create LLM
   

    llm = ChatMistralAI(
        model="mistral-small-latest",
        temperature=0,
        api_key=mistral_api_key
    )

    # Create RAG chain


    rag_chain = create_rag_chain(
        llm,
        retriever
    )


    st.success("PDF is ready! You can now ask questions.")

    # Store chain in session
    st.session_state.rag_chain = rag_chain

    # Initialize chat history

    if "chat_history" not in st.session_state:

        st.session_state.chat_history = []


# Chat


if "rag_chain" in st.session_state:

    question = st.chat_input(
        "Ask something about your PDF..."
    )


    if question:

        # Display user message

        with st.chat_message("user"):

            st.write(question)


        # Get response

        response = st.session_state.rag_chain.invoke({

            "input": question,

            "chat_history":
                st.session_state.chat_history
        })


        answer = response["answer"]


        # Display AI response

        with st.chat_message("assistant"):

            st.write(answer)


        # Update chat history

        st.session_state.chat_history.append(

            HumanMessage(
                content=question
            )
        )


        st.session_state.chat_history.append(

            AIMessage(
                content=answer
            )
        )