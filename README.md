# 📚 AI Knowledge Navigator

An AI-powered Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions about their content.

The system retrieves the most relevant information from the uploaded document and uses a Mistral LLM to generate context-aware answers.

---

## 🚀 Features

- 📄 Upload PDF documents
- 🔍 Extract and process PDF content
- ✂️ Split documents into meaningful chunks
- 🧠 Generate vector embeddings
- 🗂️ Store embeddings using FAISS
- 🔎 Retrieve relevant document chunks
- 🤖 Generate answers using Mistral LLM
- 💬 Conversational question answering
- 🧠 Context-aware conversations
- 🌐 Interactive Streamlit interface

---

## 🏗️ Architecture

```text
                    User
                     │
                     ▼
              Upload PDF
                     │
                     ▼
              PDF Processing
                     │
                     ▼
              Document Chunking
                     │
                     ▼
                Embeddings
                     │
                     ▼
                FAISS Store
                     │
                     ▼
                 Retriever
                     │
              Relevant Chunks
                     │
                     ▼
                RAG Chain
                     │
                     ▼
               Mistral LLM
                     │
                     ▼
                  Answer
```
