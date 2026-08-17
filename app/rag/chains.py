from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_history_aware_retriever
from rag.prompts import contextualize_q_prompt,qa_prompt
def create_rag_chain(llm,retriever):
    history_aware_retriever=create_history_aware_retriever(llm,retriever,contextualize_q_prompt)
    question_answer_chain=create_stuff_documents_chain(llm,qa_prompt)
    rag_chain=create_retrieval_chain(history_aware_retriever,question_answer_chain)
    return rag_chain

## the chat User->question->chat history->contextualize prompt->standalone question->retriever->relevant documents->QA prompt ->llm-> answer