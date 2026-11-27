
import os
import csv
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

chroma_client = chromadb.PersistentClient(
    path="chroma_db"
)

# Load Day12 corpus
document_path = Path("documents/hr_leave_policy.txt")

if not document_path.exists():
    raise FileNotFoundError("HR Leave Policy document not found.")

text = document_path.read_text(encoding="utf-8")


# 1. Fixed character chunking: 500 characters
def fixed_chunking(text):
    return [
        text[i:i + 500]
        for i in range(0, len(text), 500)
    ]


# 2. Recursive chunking: 800 characters, 100 overlap
def recursive_chunking(text):
    separators = ["\n\n", "\n", ". ", " ", ""]

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + 800, len(text))

        if end < len(text):
            search_start = start + 560
            boundary = -1

            for separator in separators:
                if separator:
                    position = text.rfind(
                        separator,
                        search_start,
                        end
                    )

                    if position > boundary:
                        boundary = position + len(separator)

            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(start + 1, end - 100)

    return chunks


# Generate Gemini embeddings
def generate_embeddings(texts):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts
    )

    return [item.values for item in response.embeddings]


# Create separate ChromaDB collections
def create_collection(name, chunks):

    try:
        chroma_client.delete_collection(name)
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"}
    )

    embeddings = generate_embeddings(chunks)

    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings
    )

    return collection


# Apply both chunkers
fixed_chunks = fixed_chunking(text)
recursive_chunks = recursive_chunking(text)

fixed_collection = create_collection(
    "fixed_500",
    fixed_chunks
)

recursive_collection = create_collection(
    "recursive_800",
    recursive_chunks
)


# Five test queries
queries = [
    "How many casual leave and sick leave days are provided annually?",
    "How many days in advance must casual leave be applied for?",
    "When can an employee apply for sick leave?",
    "Are half-day casual leave and sick leave allowed?",
    "When are annual leave balances credited?"
]


# Compare top-3 retrieval results
results = []

for query in queries:

    query_embedding = generate_embeddings([query])[0]

    for strategy, collection in [
        ("Fixed 500 characters", fixed_collection),
        ("Recursive 800/100", recursive_collection)
    ]:

        retrieved = collection.query(
            query_embeddings=[query_embedding],
            n_results=3
        )

        for rank in range(3):
            results.append({
                "Query": query,
                "Chunker": strategy,
                "Rank": rank + 1,
                "Chunk ID": retrieved["ids"][0][rank],
                "Distance": retrieved["distances"][0][rank],
                "Retrieved Text": retrieved["documents"][0][rank]
            })


# Save comparison CSV
with open(
    "chunking_comparison.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "Query",
            "Chunker",
            "Rank",
            "Chunk ID",
            "Distance",
            "Retrieved Text"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


# Save summary
with open(
    "chunking_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("DAY 13 - CHUNKING STRATEGY COMPARISON\n\n")

    file.write(f"Document: {document_path.name}\n")
    file.write(f"Fixed chunks: {len(fixed_chunks)}\n")
    file.write(f"Recursive chunks: {len(recursive_chunks)}\n\n")

    for query in queries:
        file.write(f"Query: {query}\n\n")

        for strategy in [
            "Fixed 500 characters",
            "Recursive 800/100"
        ]:
            file.write(f"Strategy: {strategy}\n")

            for item in results:
                if (
                    item["Query"] == query
                    and item["Chunker"] == strategy
                ):
                    file.write(
                        f"Rank: {item['Rank']}\n"
                        f"Distance: {item['Distance']:.4f}\n"
                        f"Text: {item['Retrieved Text']}\n\n"
                    )

        file.write("-" * 60 + "\n\n")


print("Chunking comparison completed!")
print(f"Fixed chunks: {len(fixed_chunks)}")
print(f"Recursive chunks: {len(recursive_chunks)}")
print("Results saved successfully.")
