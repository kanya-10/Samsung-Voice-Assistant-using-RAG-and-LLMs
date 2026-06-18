from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

from voice_input import record_audio
from voice_input import transcribe_audio

from voice_output import speak

load_dotenv()

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Chroma
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

chat_history = []

while True:
    print("\n🎤 Speak now...")

    record_audio(duration=5)

    question = transcribe_audio().strip()

    if not question:
        print("Didn't catch that. Please try again.")
        continue

    print("\nYou:", question)

    question_lower = question.lower()

    if any(
    word in question_lower
    for word in ["bye", "exit", "quit", "goodbye","thanks", "thank you"]
    ):
        speak("Goodbye!")
        break

    # Memory
    history_text = ""

    for chat in chat_history[-5:]:

        history_text += f"""
User: {chat['user']}
Assistant: {chat['assistant']}
"""

    # Retrieval
    docs = retriever.invoke(question)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are a Samsung support assistant.

Conversation History:
{history_text}

Knowledge Base Context:
{context}

Current Question:
{question}

You MUST answer only using the provided context.

If the answer is not present,
reply exactly:

I couldn't find information about that in the Samsung knowledge base.
"""

    response = llm.invoke(prompt)

    answer = response.content

    chat_history.append(
        {
            "user": question,
            "assistant": answer
        }
    )

    print("\nAssistant:", answer)

    try:
        speak(answer)
    except Exception as e:
        print(f"TTS Error: {e}")