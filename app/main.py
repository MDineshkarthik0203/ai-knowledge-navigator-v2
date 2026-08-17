import os
from app.config import mistral_api_key
from langchain_mistralai import ChatMistralAI
from app.rag.documents import load_pdf
from app.rag.splitter import split_documents
from app.rag.embeddings import get_embeddings
from app.rag.retriever import create_vectorstore, create_retriever,save_vectorstore,load_vectorstore
from app.rag.chains import create_rag_chain
from langchain_core.messages import AIMessage,HumanMessage

file_path="data/documents/Machine_learning_Full_concept.pdf"
##embedding the chunks
embeddings=get_embeddings()



vectorstore_path="vectorstore/faiss_index"
if os.path.exists(vectorstore_path):
    print("loading existing vectorstore")
    vectorstore=load_vectorstore(
        vectorstore_path,
        embeddings
    )
else:
    print("creating new vector store")
    ##load the documents
    documents=load_pdf(file_path)
    
    ##split the documents into small chunks
    chunks=split_documents(documents)
    vectorstore=create_vectorstore(chunks,embeddings)
    save_vectorstore(
        vectorstore,
        vectorstore_path
    )
    print("vector store saved")

##retrieve the documents
retriever=create_retriever(vectorstore)

##create llm
llm=ChatMistralAI(model="mistral-small-latest",
                  temperature=0,
                  api_key=mistral_api_key)

rag_chain=create_rag_chain(llm,retriever)
chat_history=[]
while True:
    question=input("You:")
    if question.lower()=="exit":
        print("Good Bye")
        break
    response=rag_chain.invoke(
        {
            "input":question,
            "chat_history":chat_history
        }
    )
    answer=response["answer"]
    print("\n Answer:",answer)
    chat_history.append(
        HumanMessage(content=question)
    )
    chat_history.append(
        AIMessage(content=answer)
    )
