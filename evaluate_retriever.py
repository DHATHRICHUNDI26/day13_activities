
import os
import time
import chromadb
import pandas as pd
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

chroma_client = chromadb.PersistentClient(path="../Day12/chroma_db")
collection = chroma_client.get_collection(name="rag_documents")


questions = [
    {
        "question": "What is machine learning?",
        "relevant_ids": ["file1_2", "file1_1"]
    },
    {
        "question": "Where is machine learning used?",
        "relevant_ids": ["file1_3", "file1_2"]
    },
    {
        "question": "What is supervised learning?",
        "relevant_ids": ["file9_2", "file9_1"]
    },
    {
        "question": "What is unsupervised learning?",
        "relevant_ids": ["file10_2", "file10_1"]
    },
    {
        "question": "What is deep learning?",
        "relevant_ids": ["file3_2", "file3_1"]
    },
    {
        "question": "What is natural language processing?",
        "relevant_ids": ["file6_2", "file6_1"]
    },
    {
        "question": "What is computer vision?",
        "relevant_ids": ["file7_2", "file7_1"]
    },
    {
        "question": "How does reinforcement learning train agents?",
        "relevant_ids": ["file11_2", "file11_1"]
    },
    {
        "question": "What is model evaluation?",
        "relevant_ids": ["file13_2", "file13_1"]
    },
    {
        "question": "What is data preprocessing?",
        "relevant_ids": ["file12_2", "file12_1"]
    }
]

def evaluate_retriever(questions, retrieved_results, k):
    hits, reciprocal_ranks = 0, []
    for item, retrieved in zip(questions, retrieved_results):
        relevant = set(item["relevant_ids"])
        ranks = [i + 1 for i, chunk in enumerate(retrieved[:k]) if chunk in relevant]
        hits += bool(ranks)
        reciprocal_ranks.append(1 / min(ranks) if ranks else 0)
    return hits / len(questions), sum(reciprocal_ranks) / len(questions)

question_texts = [item["question"] for item in questions]

for attempt in range(3):
    try:
        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=question_texts
        )
        break
    except Exception:
        if attempt == 2:
            raise
        time.sleep(5)

embeddings = [item.values for item in response.embeddings]

retrieval = collection.query(
    query_embeddings=embeddings,
    n_results=5
)

retrieved_results = retrieval["ids"]

results = []
for k in [3, 5]:
    hit_rate, mrr = evaluate_retriever(questions, retrieved_results, k)
    results.append({"K": k, "Hit Rate": hit_rate, "MRR": mrr})

pd.DataFrame(results).to_csv("retriever_evaluation.csv", index=False)
print("Evaluation completed. Results saved.")
