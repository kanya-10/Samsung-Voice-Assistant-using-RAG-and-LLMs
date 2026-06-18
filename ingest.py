import json

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Load scraped data
with open("scraped_content.json", "r", encoding="utf-8") as f:
    scraped_data = json.load(f)

documents = []

for item in scraped_data:
    documents.append(
        Document(
            page_content=item["content"],
            metadata={
                "title": item["title"],
                "url": item["url"]
            }
        )
    )

# Chunking
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Chroma DB
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db"
)

print("Knowledge base created successfully!")