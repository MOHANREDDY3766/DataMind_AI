import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ingestion import load_csv
from src.analytics import get_kpis
from src.anomaly import detect_anomalies
from src.ml import train_model
from src.rag import retrieve_evidence
from src import agent


@pytest.fixture(scope="module")
def dataset():
    path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "business_data.csv"
    )
    return load_csv(path)[0]


def test_dataset(dataset):

    assert len(dataset) == 5000
    assert dataset.isna().sum().sum() == 0
    assert (dataset.loc[dataset["returned"] == 1, "revenue"] == 0).all()


def test_kpis(dataset):

    kpis = get_kpis(dataset).iloc[0]

    assert kpis["total_transactions"] == 5000
    assert np.isclose(kpis["total_revenue"], dataset["revenue"].sum())


def test_anomalies(dataset):

    result = detect_anomalies(
        dataset,
        ["quantity", "unit_price"]
    )

    assert result["is_anomaly"].sum() == 100


def test_rag(dataset):

    evidence = retrieve_evidence(
        dataset,
        "Which category has the highest return rate?",
        demo=True
    )

    assert len(evidence["retrieved_documents"]) > 0

    assert any(
        "return rates" in doc["topic"]
        for doc in evidence["retrieved_documents"]
    )


def test_classification(dataset):

    model, metrics = train_model(
        dataset,
        target="returned",
        features=["category", "quantity", "discount"],
        task="classification"
    )

    assert 0 <= metrics["accuracy"] <= 1

    prediction = model.predict(
        dataset[["category", "quantity", "discount"]].head(1)
    )

    assert len(prediction) == 1


def test_regression():

    df = pd.DataFrame({
        "x": range(100),
        "y": np.arange(100) * 3
    })

    _, metrics = train_model(
        df,
        target="y",
        features=["x"],
        task="regression"
    )

    assert np.isfinite(metrics["mae"])
    assert np.isfinite(metrics["r2"])


@pytest.mark.parametrize("nested", [True, False])
def test_agent_arguments(dataset, monkeypatch, nested):

    arguments = {
        "features": ["quantity", "unit_price"]
    }

    step = (
        {"tool": "anomaly", "arguments": arguments}
        if nested
        else {"tool": "anomaly", **arguments}
    )

    def mock_llm(question, evidence, api_key=None):

        if "available_tools" in evidence:
            return json.dumps({"steps": [step]})

        return "Mock AI response"

    monkeypatch.setattr(agent, "ask_llm", mock_llm)

    result = agent.run_agent(
        dataset,
        "Detect anomalies",
        demo=True
    )

    tool_result = result["evidence"]["tool_results"][0]

    assert "error" not in tool_result
    assert tool_result["result"]["anomalies_detected"] == 100