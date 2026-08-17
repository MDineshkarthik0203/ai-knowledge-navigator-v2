from langchain_community.vectorstores import FAISS
def create_vectorstore(chunks,embeddings):
    vectorstore=FAISS.from_documents(chunks,embeddings)
    return vectorstore

## save this to the vector store
def save_vectorstore(vectorstore,path):
    vectorstore.save_local(path)

##when we want we will load from the vectorstore
def load_vectorstore(path,embeddings):
    vectorstore=FAISS.load_local(
        path,
        embeddings,
        allow_dangerous_deserialization=True
    )
    return vectorstore
def create_retriever(vectorstore,k=4):
    retriever=vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k":k}
    )
    return retriever