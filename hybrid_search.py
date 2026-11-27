
import os
import csv
import re

import chromadb
from dotenv import load_dotenv
from google import genai
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

load_dotenv()

# Gemini client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# ChromaDB client
chroma_client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = chroma_client.get_collection(
    name="recursive_800"
)

# Load existing chunks from ChromaDB
stored_data = collection.get(
    include=["documents"]
)

documents = stored_data["documents"]
chunk_ids = stored_data["ids"]

if not documents:
    raise ValueError("No chunks found in ChromaDB. Run the indexing script first.")

# BM25 keyword retriever
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


tokenized_documents = [
    tokenize(doc)
    for doc in documents
]

bm25 = BM25Okapi(tokenized_documents)

# Cross-encoder model
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# Test queries
queries = [
    "How many casual leave and sick leave days are provided annually?",
    "How many days in advance must casual leave be applied for?",
    "When can an employee apply for sick leave?",
    "Are half-day casual leave and sick leave allowed?",
    "When are annual leave balances credited?"
]


# Vector retrieval
def vector_retrieval(query, top_k=10):

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=[query]
    )

    query_embedding = response.embeddings[0].values

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, len(documents))
    )

    return results["ids"][0]


# BM25 retrieval
def bm25_retrieval(query, top_k=10):

    scores = bm25.get_scores(tokenize(query))

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    return [
        chunk_ids[i]
        for i in ranked_indices[:top_k]
    ]


# Reciprocal Rank Fusion
def reciprocal_rank_fusion(
    rankings,
    k=60,
    top_k=10
):

    fused_scores = {}

    for ranking in rankings:

        for rank, doc_id in enumerate(ranking, start=1):

            fused_scores[doc_id] = (
                fused_scores.get(doc_id, 0)
                + 1 / (k + rank)
            )

    return sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )[:top_k]


# Cross-encoder reranking
def rerank_results(query, candidate_ids):

    document_lookup = dict(zip(chunk_ids, documents))

    pairs = [
        (query, document_lookup[doc_id])
        for doc_id in candidate_ids
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(candidate_ids, scores),
        key=lambda item: item[1],
        reverse=True
    )

    return ranked


# Save comparison results
results = []

for query in queries:

    vector_results = vector_retrieval(query, top_k=10)

    bm25_results = bm25_retrieval(query, top_k=10)

    fused_results = reciprocal_rank_fusion(
        [vector_results, bm25_results],
        k=60,
        top_k=10
    )

    reranked_results = rerank_results(
        query,
        fused_results
    )

    document_lookup = dict(zip(chunk_ids, documents))

    # Store individual retrieval rankings
    for method, ranking in [
        ("Vector Search", vector_results),
        ("BM25 Search", bm25_results),
        ("RRF Fusion", fused_results)
    ]:

        for rank, doc_id in enumerate(ranking, start=1):

            results.append({
                "Query": query,
                "Method": method,
                "Rank": rank,
                "Chunk ID": doc_id,
                "Score": "",
                "Retrieved Text": document_lookup[doc_id]
            })

    # Store cross-encoder rankings
    for rank, (doc_id, score) in enumerate(
        reranked_results,
        start=1
    ):

        results.append({
            "Query": query,
            "Method": "Cross-Encoder Reranking",
            "Rank": rank,
            "Chunk ID": doc_id,
            "Score": float(score),
            "Retrieved Text": document_lookup[doc_id]
        })


# Export CSV
with open(
    "hybrid_retrieval_comparison.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "Query",
            "Method",
            "Rank",
            "Chunk ID",
            "Score",
            "Retrieved Text"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


# Export summary
with open(
    "hybrid_retrieval_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("DAY 13 - HYBRID RETRIEVAL COMPARISON\n\n")

    for query in queries:

        file.write(f"QUERY: {query}\n\n")

        for method in [
            "Vector Search",
            "BM25 Search",
            "RRF Fusion",
            "Cross-Encoder Reranking"
        ]:

            file.write(f"{method}:\n")

            matching = [
                item for item in results
                if item["Query"] == query
                and item["Method"] == method
            ]

            for item in matching[:3]:
                file.write(
                    f"Rank {item['Rank']} | "
                    f"Chunk: {item['Chunk ID']} | "
                    f"Score: {item['Score']}\n"
                )

                file.write(
                    item["Retrieved Text"] + "\n\n"
                )

        file.write("-" * 70 + "\n\n")


print("Hybrid retrieval comparison completed!")
print("Results saved to hybrid_retrieval_comparison.csv")
print("Top results saved to hybrid_retrieval_summary.txt")
