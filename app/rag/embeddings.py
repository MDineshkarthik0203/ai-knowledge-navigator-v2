from langchain_mistralai import MistralAIEmbeddings

def get_embeddings():
    embeddings=MistralAIEmbeddings(model="mistral-embed")
    return embeddings