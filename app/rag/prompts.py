from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
# Prompt 1:
# Converts a follow-up question into a standalone question

contextualize_q_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Given the chat history and the latest user question,
        rewrite the question so that it can be understood
        without the chat history.

        Do not answer the question.
        Only rewrite it as a standalone question.
        """
    ),

    MessagesPlaceholder("chat_history"),

    (
        "human",
        "{input}"
    )
])


# Prompt 2:
# Generates the final answer using retrieved documents

qa_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an AI assistant that answers questions using
        the provided context.

        Answer the question using only the information
        available in the context.

        If the answer is not present in the context,
        say:

        "I don't know based on the provided documents."

        Context:
        {context}
        """
    ),

    MessagesPlaceholder("chat_history"),

    (
        "human",
        "{input}"
    )
])