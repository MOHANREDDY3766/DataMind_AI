import json
from pathlib import Path

from src.ingestion import load_csv
from src.analytics import get_kpis, group_analysis, monthly_revenue
from src.anomaly import detect_anomalies
from src.ml import train_model
from src.rag import retrieve_evidence
from src.llm import ask_llm


def run_agent(df, question, demo=False, api_key=None):

    if not question.strip() or len(question) > 1000:
        raise ValueError("Enter a question within 1000 characters.")

    numeric = [
        c for c in df.select_dtypes(include="number").columns
        if not c.lower().endswith("_id")
    ]

    tools = {
        "retrieve": "Retrieve relevant dataset evidence.",
        "group": "Group a numeric metric by a column. Requires group_by and metric.",
        "anomaly": "Detect anomalies. Requires a list named features."
    }

    if {"revenue", "quantity", "returned"}.issubset(df.columns):
        tools["kpis"] = "Calculate business KPIs."

    if {"date", "revenue"}.issubset(df.columns):
        tools["trend"] = "Calculate monthly revenue trends."

    if demo:
        tools["ml"] = "Train and evaluate the demo return prediction model."

    # STEP 1: AI planning
    raw_plan = ask_llm(
        "Plan how to answer this question: " + question
        + '\nReturn only a JSON object with a "steps" list.'
          ' Each step must contain a "tool" name and any required arguments.'
          ' Select no more than three tools.',
        {
            "available_tools": tools,
            "columns": df.columns.tolist(),
            "numeric_features": numeric
        },
        api_key=api_key
    )

    # Parse and validate the plan
    try:
        raw_plan = raw_plan.strip()

        if raw_plan.startswith("```"):
            raw_plan = raw_plan.split("\n", 1)[1].rsplit("```", 1)[0]

        steps = json.loads(raw_plan)["steps"]

        if not isinstance(steps, list):
            raise ValueError("Invalid steps.")

        steps = [
            step for step in steps[:3]
            if isinstance(step, dict)
            and isinstance(step.get("tool"), str)
            and step["tool"] in tools
        ]

    except (ValueError, KeyError, TypeError, IndexError):
        steps = []

    if not steps:
        steps = [{"tool": "retrieve"}]

    # STEP 2: Execute only approved tools
    results = []

    for step in steps:
        nested_args = step.get('arguments', {})
        if isinstance(nested_args, dict):
            step = {**step, **{k: v for k, v in nested_args.items() if k in ('features', 'group_by', 'metric')}}
        tool = step["tool"]
        args = step.get("arguments", step)
        if not isinstance(args, dict):
            args = step

        try:

            if tool == "retrieve":
                result = retrieve_evidence(df, question, demo=demo)

            elif tool == "kpis":
                result = get_kpis(df).to_dict("records")

            elif tool == "trend":
                result = monthly_revenue(df).to_dict("records")

            elif tool == "group":

                group = step.get("group_by")
                metric = step.get("metric")

                if group not in df.columns or metric not in numeric:
                    raise ValueError("Invalid grouping arguments.")

                result = group_analysis(
                    df, group, metric
                ).head(12).to_dict("records")

            elif tool == "anomaly":

                features = step.get("features", [])

                if (
                    not isinstance(features, list)
                    or not 1 <= len(features) <= 5
                    or not all(f in numeric for f in features)
                ):
                    raise ValueError("Invalid anomaly features.")

                detected = detect_anomalies(df, features)
                anomalies = detected[detected["is_anomaly"]]

                result = {
                    "total_records": len(detected),
                    "anomalies_detected": len(anomalies),
                    "features": features,
                    "anomaly_summary": anomalies[features]
                        .describe().to_dict()
                }

            elif tool == "ml":

                _, result = train_model(
                    df,
                    target="returned",
                    features=[
                        "region", "category", "quantity",
                        "unit_price", "discount"
                    ],
                    task="classification"
                )

            results.append({
                "source_id": f"T{len(results) + 1}",
                "tool": tool,
                "result": result
            })

        except Exception as error:

            results.append({
                "tool": tool,
                "error": str(error)
            })

    # STEP 3: Generate grounded analytical response
    evidence = {
        "dataset_type": "Synthetic demonstration" if demo else "Uploaded data",
        "currency": "Not specified",
        "tool_results": results
    }

    answer = ask_llm(
        question
        + "\nCite tool source IDs. Distinguish findings from hypotheses. "
          "Do not invent benchmarks, currency or causal relationships.",
        evidence,
        api_key=api_key
    )

    return {
        "plan": steps,
        "evidence": evidence,
        "answer": answer
    }


if __name__ == "__main__":

    path = Path(__file__).resolve().parents[1] / "data" / "business_data.csv"

    df, _ = load_csv(path)

    result = run_agent(
        df,
        "Analyze business performance and identify unusual transactions.",
        demo=True
    )

    print("\nAGENT PLAN:")
    print(json.dumps(result["plan"], indent=2))

    print("\nAI ANALYSIS:")
    print(result["answer"])