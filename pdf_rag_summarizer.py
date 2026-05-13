"""PDF RAG Summarizer / Q&A CLI

What it does:
- Extracts text from a PDF
- Splits the text into chunks
- Creates embeddings for each chunk
- Stores chunks in a simple in-memory vector index
- Lets you either:
  1) summarize the PDF, or
  2) ask a question about it

Install:
  pip install openai pypdf

Set your key:
  export OPENAI_API_KEY='your_key_here'

Examples:
  python pdf_rag_summarizer.py --pdf report.pdf --summarize
  python pdf_rag_summarizer.py --pdf report.pdf --ask "What risks are mentioned?"

Notes:
- This script uses OpenAI embeddings + semantic search (cosine similarity).
- For scanned PDFs, add OCR first; text extraction alone will not work well.
- Model names are configurable through environment variables.
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from io import BytesIO
from typing import List, Sequence, Tuple

from pypdf import PdfReader
from openai import OpenAI


EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
ANSWER_MODEL = os.getenv("OPENAI_ANSWER_MODEL", "gpt-4.1-mini")
MAX_CHARS_PER_CHUNK = int(os.getenv("MAX_CHARS_PER_CHUNK", "4000"))
TOP_K = int(os.getenv("TOP_K", "5"))


@dataclass
class ChunkRecord:
    text: str
    page_range: str
    embedding: List[float]


def extract_text_from_pdf(path: str) -> str:
    """Extract text from each PDF page and preserve page markers."""
    with open(path, "rb") as f:
        pdf_bytes = f.read()

    reader = PdfReader(BytesIO(pdf_bytes))
    page_blocks: List[str] = []

    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            page_blocks.append(f"[Page {i}]\n{text}")

    return "\n\n".join(page_blocks).strip()


def chunk_text(text: str, max_chars: int = MAX_CHARS_PER_CHUNK) -> List[str]:
    """Split text into chunks without making them too large."""
    if not text:
        return []

    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            for i in range(0, len(para), max_chars):
                chunks.append(para[i : i + max_chars])
            continue

        candidate = para if not current else current + "\n" + para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            current = para

    if current:
        chunks.append(current.strip())

    return chunks


def build_page_range(chunk_text_value: str) -> str:
    """Best-effort page range label based on the markers embedded in the text."""
    pages = []
    for line in chunk_text_value.splitlines():
        line = line.strip()
        if line.startswith("[Page ") and "]" in line:
            try:
                page_num = int(line.split("[Page ", 1)[1].split("]", 1)[0])
                pages.append(page_num)
            except Exception:
                pass
    if not pages:
        return "unknown"
    if len(pages) == 1:
        return f"page {pages[0]}"
    return f"pages {min(pages)}-{max(pages)}"


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def embed_texts(client: OpenAI, texts: List[str]) -> List[List[float]]:
    """Create embeddings for a list of texts."""
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]


def build_vector_index(client: OpenAI, chunks: List[str]) -> List[ChunkRecord]:
    """Create chunk records with embeddings."""
    if not chunks:
        return []

    embeddings = embed_texts(client, chunks)
    records: List[ChunkRecord] = []

    for chunk_text_value, embedding in zip(chunks, embeddings):
        records.append(
            ChunkRecord(
                text=chunk_text_value,
                page_range=build_page_range(chunk_text_value),
                embedding=embedding,
            )
        )

    return records


def retrieve_top_k(
    records: List[ChunkRecord],
    query_embedding: Sequence[float],
    top_k: int = TOP_K,
) -> List[Tuple[ChunkRecord, float]]:
    scored = [
        (record, cosine_similarity(record.embedding, query_embedding))
        for record in records
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def summarize_pdf(client: OpenAI, records: List[ChunkRecord]) -> str:
    """Summarize the PDF using chunk summaries + final synthesis."""
    if not records:
        return "No extractable text was found in the PDF."

    chunk_summaries: List[str] = []
    for idx, record in enumerate(records, start=1):
        resp = client.responses.create(
            model=ANSWER_MODEL,
            input=[
                {
                    "role": "system",
                    "content": "You summarize document chunks clearly and accurately.",
                },
                {
                    "role": "user",
                    "content": (
                        "Summarize this PDF chunk in simple English. "
                        "Keep only the most important points.\n\n"
                        f"Chunk {idx} ({record.page_range}):\n{record.text}"
                    ),
                },
            ],
        )
        chunk_summaries.append(resp.output_text.strip())

    combined = "\n\n".join(
        f"Chunk {i + 1} ({records[i].page_range}):\n{summary}"
        for i, summary in enumerate(chunk_summaries)
    )

    final_resp = client.responses.create(
        model=ANSWER_MODEL,
        input=[
            {
                "role": "system",
                "content": "You combine partial summaries into one final document summary.",
            },
            {
                "role": "user",
                "content": (
                    "Combine these chunk summaries into one clear final summary. "
                    "Use simple English and include the main ideas only.\n\n"
                    f"{combined}"
                ),
            },
        ],
    )

    return final_resp.output_text.strip()


def answer_question(client: OpenAI, records: List[ChunkRecord], question: str) -> str:
    """Answer a question using top relevant chunks from the vector index."""
    if not records:
        return "No extractable text was found in the PDF."

    question_embedding = embed_texts(client, [question])[0]
    top_matches = retrieve_top_k(records, question_embedding, top_k=TOP_K)

    context_blocks = []
    for rank, (record, score) in enumerate(top_matches, start=1):
        context_blocks.append(
            f"[Match {rank}] similarity={score:.3f}, {record.page_range}\n{record.text}"
        )

    context = "\n\n".join(context_blocks)

    resp = client.responses.create(
        model=ANSWER_MODEL,
        input=[
            {
                "role": "system",
                "content": (
                    "You answer questions using only the provided PDF context. "
                    "If the answer is not in the context, say you cannot find it."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"PDF context:\n{context}\n\n"
                    "Answer in simple English."
                ),
            },
        ],
    )

    return resp.output_text.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="PDF summarizer and Q&A using embeddings + vector search.")
    parser.add_argument("--pdf", required=True, help="Path to the PDF file")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--summarize", action="store_true", help="Generate a summary of the PDF")
    group.add_argument("--ask", type=str, help="Ask a question about the PDF")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set.")

    client = OpenAI(api_key=api_key)

    full_text = extract_text_from_pdf(args.pdf)
    if not full_text:
        raise SystemExit(
            "No text could be extracted from the PDF. If it is scanned, add OCR first."
        )

    chunks = chunk_text(full_text)
    print(f"Extracted {len(chunks)} chunks from the PDF.")
    records = build_vector_index(client, chunks)

    if args.summarize:
        print("\n=== FINAL SUMMARY ===\n")
        print(summarize_pdf(client, records))
    else:
        print("\n=== ANSWER ===\n")
        print(answer_question(client, records, args.ask))


if __name__ == "__main__":
    main()
