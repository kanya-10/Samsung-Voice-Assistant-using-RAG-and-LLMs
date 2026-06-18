import tempfile
import streamlit as st
from dotenv import load_dotenv
from streamlit_mic_recorder import mic_recorder

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

from faster_whisper import WhisperModel
from gtts import gTTS

load_dotenv()

# -----------------------------------
# PAGE CONFIG
# -----------------------------------
st.set_page_config(
    page_title="Samsung Voice Assistant",
    page_icon="🎤",
    layout="wide"
)

st.title("🎤 Samsung Voice Assistant")
st.caption("Voice + RAG + Groq + ChromaDB")

# -----------------------------------
# SESSION STATE
# -----------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------------
# LOAD COMPONENTS
# -----------------------------------
@st.cache_resource
def load_components():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 5}
    )

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0
    )

    whisper = WhisperModel(
        "small",
        device="cpu",
        compute_type="int8"
    )

    return retriever, llm, whisper


retriever, llm, whisper = load_components()



def rewrite_question(question, history):

    rewrite_prompt = f"""
You are a query rewriting assistant.

If the user's question is already complete,
return it unchanged.

Only rewrite when the question depends on previous context.

Examples:

What does it cover?
→ What does Samsung Care+ cover?

Can I use it abroad?
→ Can Samsung Care+ be used abroad?

Tell me more
→ Tell me more about Samsung Care+

What is Samsung Care+?
→ What is Samsung Care+?

Thank you
→ Thank you

Bye
→ Bye

Conversation History:
{history}

Latest Question:
{question}

Return ONLY the rewritten question.
"""

    response = llm.invoke(rewrite_prompt)

    return response.content.strip()

    response = llm.invoke(rewrite_prompt)

    return response.content.strip()

# -----------------------------------
# SIDEBAR
# -----------------------------------
with st.sidebar:

    st.header("⚙️ System")

    st.write("LLM: Llama 3.3 70B")
    st.write("Embeddings: MiniLM-L6-v2")
    st.write("Vector DB: ChromaDB")
    st.write("Whisper: Small")

    st.divider()

    if st.button("🗑️ Clear Chat"):

        st.session_state.messages = []

        st.rerun()

# -----------------------------------
# VOICE RECORDER
# -----------------------------------
audio = mic_recorder(
    start_prompt="🎤 Start Recording",
    stop_prompt="⏹️ Stop Recording",
    key="voice"
)

# -----------------------------------
# DISPLAY CHAT HISTORY
# -----------------------------------
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# -----------------------------------
# TEXT INPUT
# -----------------------------------
text_question = st.chat_input(
    "Ask anything about Samsung..."
)

# -----------------------------------
# VOICE INPUT
# -----------------------------------
voice_question = None

if audio:

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".wav"
    ) as temp_audio:

        temp_audio.write(audio["bytes"])

        audio_path = temp_audio.name

    segments, _ = whisper.transcribe(
        audio_path
    )

    voice_question = "".join(
        segment.text
        for segment in segments
    ).strip()

    st.success(
        f"Recognized: {voice_question}"
    )

# -----------------------------------
# FINAL QUESTION
# -----------------------------------
question = voice_question or text_question

if question:
    question = question.strip()

# -----------------------------------
# EXIT HANDLING
# -----------------------------------
if question:

    lower_question = question.lower()

    if any(
        word in lower_question
        for word in [
            "bye",
            "goodbye",
            "exit",
            "quit"
        ]
    ):

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": "Goodbye! 👋"
            }
        )

        st.rerun()

# -----------------------------------
# PROCESS QUESTION
# -----------------------------------
if question:

    # User Message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    # -----------------------------------
    # BUILD HISTORY
    # -----------------------------------
    history = ""

    for msg in st.session_state.messages[-8:]:

        history += (
            f"{msg['role']}: "
            f"{msg['content']}\n"
        )

    # -----------------------------------
    # HISTORY AWARE QUESTION
    # -----------------------------------
    standalone_question = rewrite_question(
        question,
        history
    )

    st.caption(
        f"🔍 Searching for: {standalone_question}"
    )

    # -----------------------------------
    # RETRIEVAL
    # -----------------------------------
    docs = retriever.invoke(
        standalone_question
    )

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    # -----------------------------------
    # FINAL PROMPT
    # -----------------------------------
    prompt = f"""
You are a Samsung support assistant.

Use ONLY the provided context.

If the answer cannot be found in the context,
reply exactly:

I couldn't find information about that in the Samsung knowledge base.

Do not use outside knowledge.
Do not guess.

Conversation History:
{history}

Knowledge Base Context:
{context}

Question:
{standalone_question}
"""

    # -----------------------------------
    # LLM RESPONSE
    # -----------------------------------
    with st.spinner("Thinking..."):

        response = llm.invoke(prompt)

    answer = response.content

    # -----------------------------------
    # SAVE ASSISTANT MESSAGE
    # -----------------------------------
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    # -----------------------------------
    # DISPLAY ANSWER
    # -----------------------------------
    with st.chat_message("assistant"):

        st.markdown(answer)

        # -----------------------------------
        # TTS
        # -----------------------------------
        try:

            tts = gTTS(
                text=answer[:1000],
                lang="en"
            )

            audio_file = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp3"
            )

            tts.save(audio_file.name)

            st.audio(
                audio_file.name,
                format="audio/mp3",
                autoplay=True
            )

        except Exception as e:

            st.warning(
                f"TTS Error: {e}"
            )

        # -----------------------------------
        # SOURCES
        # -----------------------------------
        with st.expander("📚 Sources Used"):

            for i, doc in enumerate(
                docs,
                start=1
            ):

                st.write(
                    f"Source {i}:",
                    doc.metadata.get(
                        "url",
                        "Unknown URL"
                    )
                )