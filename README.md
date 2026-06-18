# Samsung-Voice-Assistant-using-RAG-and-LLMs


## Overview

Samsung Voice Assistant is an AI-powered customer support chatbot that combines Retrieval-Augmented Generation (RAG), Large Language Models (LLMs), speech-to-text, and text-to-speech technologies.

The assistant retrieves information from Samsung's support website, stores it in a vector database, and answers user questions through both text and voice interactions.

---

## Features

* Voice Input using Whisper
* Text Input Support
* Voice Output using gTTS
* Retrieval-Augmented Generation (RAG)
* ChromaDB Vector Database
* Hugging Face Embeddings
* Groq Llama 3.3 70B LLM
* History-Aware Question Rewriting
* Samsung Knowledge Base Search
* Streamlit User Interface

---

## Tech Stack

### Frontend

* Streamlit

### LLM

* Groq
* Llama 3.3 70B Versatile

### Embeddings

* sentence-transformers/all-MiniLM-L6-v2

### Vector Database

* ChromaDB

### Speech-to-Text

* Faster Whisper

### Text-to-Speech

* gTTS

### Web Scraping

* BeautifulSoup
* Requests

---

## Architecture

User Voice/Text

↓

Whisper (Speech-to-Text)

↓

History-Aware Query Rewriter

↓

ChromaDB Retriever

↓

Groq Llama 3.3 70B

↓

Response Generation

↓

gTTS (Text-to-Speech)

↓

User

---

## Installation

### Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/Samsung-Voice-Assistant-using-RAG-and-LLMs.git

cd Samsung-Voice-Assistant-using-RAG-and-LLMs
```

### Create Virtual Environment

```bash
python -m venv .venv
```

### Activate Environment

Windows:

```bash
.venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Create Environment File

Create a .env file:

```env
GROQ_API_KEY=your_groq_api_key_here
```

---

## Run Application

```bash
streamlit run app.py
```

---

## Example Questions

* What is Samsung Care+?
* What does Samsung Care+ cover?
* Tell me about Samsung Galaxy S26 Ultra.
* What are Samsung's privacy policies?
* Can Samsung Care+ be used abroad?

---

## Future Improvements

* Multi-website knowledge bases
* User authentication
* Cloud deployment
* Advanced memory management
* Multi-language support

---
