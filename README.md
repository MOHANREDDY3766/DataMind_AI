# DataMind AI — Autonomous Business Intelligence Agent

An end-to-end AI-powered decision-support platform integrating data engineering, SQL analytics, machine learning, Generative AI, RAG and agentic workflows.

## Live Application

https://datamind-ai-mohan.streamlit.app/

## Problem Statement

Business datasets require significant manual effort to clean, analyze and interpret. DataMind AI automates parts of this process by combining analytical tools, predictive models and evidence-grounded AI responses.

## Key Features

- CSV ingestion and data quality validation
- Dynamic SQL analytics using DuckDB
- Interactive business intelligence dashboards
- Isolation Forest anomaly detection
- Random Forest classification and regression
- Automated model evaluation and baseline comparison
- TF-IDF-based Retrieval-Augmented Generation
- LLM-driven analytical tool selection
- Evidence-grounded business recommendations
- Downloadable analytical reports

## System Architecture

```mermaid
flowchart TD
    A[CSV Dataset] --> B[Data Ingestion and Validation]
    B --> C[DuckDB Analytics]
    B --> D[Machine Learning]
    B --> E[Anomaly Detection]
    C --> F[RAG Evidence Retrieval]
    D --> G[AI Agent]
    E --> G
    F --> G
    G --> H[Groq LLM]
    H --> I[Streamlit Application]
    C --> I
    D --> I
    E --> I
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Pandas | Data processing |
| NumPy | Numerical computation |
| DuckDB | SQL analytics |
| Scikit-learn | Machine learning |
| Isolation Forest | Anomaly detection |
| Random Forest | Predictive modeling |
| TF-IDF | Sparse vector retrieval |
| Cosine Similarity | Evidence ranking |
| Groq API | LLM inference |
| GPT-OSS-20B | Language model |
| Streamlit | Web application |
| Plotly | Data visualization |
| Git and GitHub | Version control |
| Streamlit Community Cloud | Deployment |

## Demonstration Results

The demonstration dataset contains 5,000 synthetic business transactions.

| Metric | Result |
|---|---:|
| Transactions | 5,000 |
| Dataset columns | 9 |
| Total revenue | 19,956,376.21 |
| Return rate | 25.56% |
| Detected anomalies | 100 |
| Classification accuracy | 73.30% |
| Balanced accuracy | 60.53% |
| Macro F1 | 61.29% |
| Majority-class baseline accuracy | 74.40% |

The classification model demonstrates the predictive pipeline, but its ordinary accuracy is below the majority-class baseline. The synthetic dataset does not establish real-world model performance.

## Project Structure

```text
DataMind_AI/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── business_data.csv
└── src/
    ├── generate_data.py
    ├── ingestion.py
    ├── analytics.py
    ├── anomaly.py
    ├── ml.py
    ├── llm.py
    ├── rag.py
    └── agent.py
```

## Local Installation

```bash
git clone https://github.com/MOHANREDDY3766/DataMind_AI.git
cd DataMind_AI
python -m venv .venv
pip install -r requirements.txt
```

Activate the virtual environment before installing dependencies.

Create `.streamlit/secrets.toml` and configure:

```toml
GROQ_API_KEY = "YOUR_API_KEY"
```

Never commit API credentials to GitHub.

Launch the application:

```bash
python -m streamlit run app.py
```

## Security and Limitations

- API credentials are stored separately from source code.
- AI tool execution uses an approved list of analytical functions.
- External LLM processing requires user authorization.
- Public AI usage is subject to application and provider quotas.
- RAG uses sparse lexical retrieval rather than dense semantic embeddings.
- LLM answers may contain errors and require verification.
- Demonstration data is synthetic and does not represent a real business.
- Additional testing is required for arbitrary uploaded datasets and regression.

## Author

Aeturi Mohan Reddy

Built as an end-to-end AI/ML, Generative AI and Agentic AI portfolio project.