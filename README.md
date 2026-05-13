# PDF RAG Summarizer

An AI-powered PDF summarizer and question-answering system using:
- OpenAI embeddings
- Semantic search
- Vector retrieval
- RAG architecture

## Features

- Extract text from PDFs
- Chunk large documents
- Generate embeddings
- Semantic similarity search
- Ask questions about PDFs
- AI-generated summaries

## Tech Stack

- Python
- OpenAI API
- pypdf
- Embeddings
- Cosine similarity
- RAG architecture

## Installation

```bash
pip install -r requirements.txt
```

Set API key:

```bash
export OPENAI_API_KEY='your_key'
```

## Usage

Summarize PDF:

```bash
python pdf_rag_summarizer.py --pdf report.pdf --summarize
```

Ask questions:

```bash
python pdf_rag_summarizer.py --pdf report.pdf --ask "What are the risks?"
```

## Architecture

```text
PDF → Text Extraction → Chunking → Embeddings → Vector Search → LLM Response
```
