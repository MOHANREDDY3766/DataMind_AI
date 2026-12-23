import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.analytics import get_kpis, group_analysis, monthly_revenue
from src.ingestion import load_csv
from src.llm import ask_llm


def build_documents(df):

    documents = []

    def add_document(topic, content):
        documents.append({
            "source_id": f"D{len(documents) + 1}",
            "topic": topic,
            "content": content
        })

    # General dataset information
    add_document("Dataset overview and data quality", {
        "rows": len(df),
        "columns": df.columns.tolist(),
        "missing_values": int(df.isna().sum().sum())
    })

    # General numerical statistics
    for col in df.select_dtypes(include="number").columns[:20]:

        values = df[col].replace(
            [float("inf"), float("-inf")], float("nan")
        ).dropna()

        if not values.empty:
            add_document(f"Numerical statistics for {col}", {
                "mean": float(values.mean()),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "count": len(values)
            })

    # Retail-specific evidence
    required = {"revenue", "quantity", "returned"}

    if required.issubset(df.columns):

        add_document(
            "Business KPIs total revenue transactions return rate",
            get_kpis(df).to_dict("records")
        )

    for group in ["category", "region"]:

        if {group, "revenue"}.issubset(df.columns):

            add_document(
                f"Revenue performance by {group}",
                group_analysis(
                    df, group, "revenue"
                ).head(20).to_dict("records")
            )

    if {"date", "revenue"}.issubset(df.columns):

        add_document(
            "Monthly revenue trends over time",
            monthly_revenue(df).to_dict("records")
        )

    if {"category", "returned"}.issubset(df.columns):

        returns = df.groupby("category")["returned"].agg(
            ["size", "mean"]
        ).reset_index()

        returns["return_rate_percent"] = (
            returns["mean"] * 100
        ).round(2)

        add_document(
            "Product category return rates returned transactions",
            returns.to_dict("records")
        )

    return documents


def retrieve_evidence(df, question, k=4, demo=False):

    documents = build_documents(df)

    texts = [
        doc["topic"] + " " + json.dumps(
            doc["content"], default=str
        )
        for doc in documents
    ]

    # Convert documents and question into vectors
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))

    document_vectors = vectorizer.fit_transform(texts)
    question_vector = vectorizer.transform([question])

    # Calculate similarity
    scores = cosine_similarity(
        question_vector, document_vectors
    )[0]

    ranked = scores.argsort()[::-1][:k]

    retrieved = [
        {
            **documents[i],
            "retrieval_score": round(float(scores[i]), 4)
        }
        for i in ranked if scores[i] > 0
    ]

    return {
        "dataset_type": "Synthetic demonstration" if demo else "Uploaded data",
        "currency": "Not specified",
        "retrieved_documents": retrieved
    }


if __name__ == "__main__":

    path = Path(__file__).resolve().parents[1] / "data" / "business_data.csv"

    df, _ = load_csv(path)

    question = "Which product category has the highest return rate?"

    evidence = retrieve_evidence(df, question, demo=True)

    print("\nRETRIEVED EVIDENCE:")
    print(json.dumps(evidence, indent=2, default=str))

    answer = ask_llm(
        question
        + " Cite the source IDs. Do not invent currency, "
          "benchmarks or causal relationships.",
        evidence
    )

    print("\nRAG ANSWER:\n")
    print(answer)