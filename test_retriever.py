from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

query = input("Ask a question: ")

docs = retriever.invoke(query)

print("\nRetrieved Documents:\n")

for i, doc in enumerate(docs, 1):
    print(f"\n===== Document {i} =====")
    print(doc.page_content[:1000])