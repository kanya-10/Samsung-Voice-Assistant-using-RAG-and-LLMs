import os
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.memory import ConversationBufferMemory

load_dotenv()

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load Chroma DB
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# Groq LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)
memory = ConversationBufferMemory(
    return_messages=True
)

while True:

    question = input("\nAsk a question: ")

    chat_history = memory.load_memory_variables({})

    history = chat_history.get("history", "")

    if question.lower() in ["exit", "quit", "bye"]:
        print("Goodbye!")
        break

    docs = retriever.invoke(question)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = prompt = f"""
You are a Samsung support assistant.

Conversation History:
{history}

Knowledge Base Context:
{context}

Current Question:
{question}

Use conversation history when the user asks
follow-up questions such as:

- it
- that
- they
- explain more
- tell me more

If the answer is not present in the knowledge base,
say:

"I couldn't find information about that in the Samsung knowledge base."
"""

    response = llm.invoke(prompt)
    memory.save_context(
    {"input": question},
    {"output": response.content}
)

    print("\nAnswer:")
    print(response.content)