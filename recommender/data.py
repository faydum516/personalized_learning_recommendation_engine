from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_catalog(rng: np.random.Generator) -> pd.DataFrame:
    rows = [
        dict(course_id="py_101", title="Python Fundamentals", domain="languages", difficulty=2, duration_h=12, modality="hands_on", synopsis="syntax, tooling, scripting for data and backend"),
        dict(course_id="py_102", title="Python for Data Wrangling", domain="languages", difficulty=3, duration_h=16, modality="hands_on", synopsis="pandas numpy cleaning feature prep"),
        dict(course_id="ml_101", title="Applied ML Foundations", domain="machine_learning", difficulty=3, duration_h=20, modality="hands_on", synopsis="supervised pipelines metrics cross validation"),
        dict(course_id="ml_102", title="Feature Engineering Patterns", domain="machine_learning", difficulty=4, duration_h=18, modality="labs", synopsis="encoding scaling leakage domain features"),
        dict(course_id="dl_101", title="Deep Learning Essentials", domain="deep_learning", difficulty=4, duration_h=28, modality="hands_on", synopsis="autograd training loops regularization cnns rnns basics"),
        dict(course_id="nlp_101", title="Modern NLP Toolkit", domain="nlp", difficulty=4, duration_h=24, modality="hands_on", synopsis="tokenization embeddings transformers prompting"),
        dict(course_id="rl_101", title="Introduction to RL", domain="rl", difficulty=5, duration_h=30, modality="mixed", synopsis="markov rewards policy gradient value iteration"),
        dict(course_id="cv_101", title="Computer Vision Workshop", domain="cv", difficulty=4, duration_h=22, modality="labs", synopsis="classification detection segmentation augmentation"),
        dict(course_id="stats_101", title="Probability and Inference", domain="statistics", difficulty=3, duration_h=16, modality="theory_lab", synopsis="distributions estimation hypothesis testing"),
        dict(course_id="linalg_101", title="Linear Algebra for ML", domain="mathematics", difficulty=3, duration_h=18, modality="theory_lab", synopsis="vectors matrices decompositions geometry"),
        dict(course_id="calculus_101", title="Optimization and Gradients", domain="mathematics", difficulty=4, duration_h=20, modality="theory_lab", synopsis="differentiation gradients convexity intuition"),
        dict(course_id="sql_101", title="SQL and Relational Modeling", domain="data_engineering", difficulty=2, duration_h=14, modality="hands_on", synopsis="joins aggregates indexing query plans"),
        dict(course_id="etl_101", title="Data Pipelines & ELT", domain="data_engineering", difficulty=4, duration_h=24, modality="labs", synopsis="orchestration idempotency quality checks"),
        dict(course_id="cloud_101", title="Cloud Data Platforms", domain="data_engineering", difficulty=3, duration_h=20, modality="hands_on", synopsis="blob warehouses serverless ingestion patterns"),
        dict(course_id="mlops_101", title="MLOps Foundations", domain="mlops", difficulty=4, duration_h=26, modality="hands_on", synopsis="experiment tracking deployment monitoring drift"),
        dict(course_id="sec_101", title="Security for ML Systems", domain="security", difficulty=4, duration_h=14, modality="mixed", synopsis="supply chain privacy adversarial audits"),
        dict(course_id="dsa_101", title="Algorithms and Complexity", domain="cs_fundamentals", difficulty=4, duration_h=30, modality="hands_on", synopsis="graphs dynamic programming amortized analysis"),
        dict(course_id="sys_101", title="Distributed Systems Basics", domain="systems", difficulty=4, duration_h=22, modality="mixed", synopsis="cap consistency hashing replication queues"),
        dict(course_id="viz_101", title="Visualization and Storytelling", domain="analytics", difficulty=2, duration_h=10, modality="labs", synopsis="chart design diagnostics narrative dashboards"),
        dict(course_id="causal_101", title="Causal Inference Primer", domain="analytics", difficulty=5, duration_h=18, modality="theory_lab", synopsis="potential outcomes dags uplift experiments"),
        dict(course_id="ethics_101", title="Responsible AI Patterns", domain="ethics", difficulty=2, duration_h=12, modality="seminar", synopsis="bias mitigation documentation governance"),
        dict(course_id="product_101", title="AI Product Sense", domain="product", difficulty=2, duration_h=10, modality="mixed", synopsis="prioritization roadmaps stakeholder communication"),
        dict(course_id="genai_101", title="Applied Generative Models", domain="genai", difficulty=4, duration_h=26, modality="hands_on", synopsis="diffusion tooling safety eval harnesses rag"),
        dict(course_id="eval_101", title="Evaluation and Benchmark Design", domain="research", difficulty=4, duration_h=16, modality="labs", synopsis="split strategies human eval robustness traps"),
        dict(course_id="paper_101", title="Paper Reading Clubs", domain="research", difficulty=5, duration_h=8, modality="seminar", synopsis="critical synthesis replication mindset"),
        dict(course_id="interview_101", title="ML Interview Intensive", domain="career", difficulty=4, duration_h=36, modality="drills", synopsis="system design modeling coding communication"),
        dict(course_id="time_101", title="Sequential Decision Systems", domain="systems", difficulty=4, duration_h=20, modality="hands_on", synopsis="forecasting control policies feedback loops"),
    ]
    df = pd.DataFrame(rows)
    df["keywords"] = (
        df["domain"]
        + " "
        + df["modality"]
        + " "
        + df["synopsis"].str.lower()
        + " "
        + rng.normal(0, 0.03, len(df)).round(4).astype(str)
    )
    return df.sort_values("course_id").reset_index(drop=True)


def prerequisite_edges() -> list[tuple[str, str]]:
    """Directed edges: (prerequisite, dependent)."""
    return [
        ("py_101", "py_102"),
        ("py_101", "ml_101"),
        ("stats_101", "ml_101"),
        ("linalg_101", "ml_101"),
        ("calculus_101", "dl_101"),
        ("ml_101", "ml_102"),
        ("ml_101", "dl_101"),
        ("dl_101", "nlp_101"),
        ("dl_101", "cv_101"),
        ("ml_101", "rl_101"),
        ("ml_101", "genai_101"),
        ("py_101", "sql_101"),
        ("sql_101", "etl_101"),
        ("py_101", "cloud_101"),
        ("ml_101", "mlops_101"),
        ("mlops_101", "sec_101"),
        ("dsa_101", "sys_101"),
        ("ml_101", "eval_101"),
        ("eval_101", "paper_101"),
        ("ml_101", "interview_101"),
        ("stats_101", "causal_101"),
        ("ml_101", "ethics_101"),
        ("ml_101", "product_101"),
        ("viz_101", "product_101"),
        ("stats_101", "time_101"),
    ]


def build_user_profiles(rng: np.random.Generator, courses_df: pd.DataFrame) -> tuple[np.ndarray, list[dict]]:
    archetypes = [
        {"label": "ML generalist track", "domain_weights": {"machine_learning": 1.4, "deep_learning": 1.25, "nlp": 1.1, "genai": 1.35}, "preferred_modality": "hands_on"},
        {"label": "Data platform engineer", "domain_weights": {"data_engineering": 1.6, "systems": 1.2}, "preferred_modality": "labs"},
        {"label": "Applied researcher", "domain_weights": {"research": 1.5, "statistics": 1.3, "deep_learning": 1.25}, "preferred_modality": "theory_lab"},
        {"label": "Product-minded builder", "domain_weights": {"product": 1.55, "mlops": 1.35, "ethics": 1.25}, "preferred_modality": "mixed"},
        {"label": "Career accelerator", "domain_weights": {"career": 1.7, "cs_fundamentals": 1.45, "machine_learning": 1.35}, "preferred_modality": "drills"},
        {"label": "Risk and governance lens", "domain_weights": {"security": 1.45, "ethics": 1.4, "mlops": 1.35}, "preferred_modality": "mixed"},
        {"label": "Multimodal specialist", "domain_weights": {"cv": 1.45, "deep_learning": 1.35, "nlp": 1.35}, "preferred_modality": "labs"},
        {"label": "Causal analytics", "domain_weights": {"analytics": 1.45, "statistics": 1.35, "mathematics": 1.2}, "preferred_modality": "theory_lab"},
    ]
    n_users = len(archetypes)
    course_ids = courses_df["course_id"].tolist()
    n_courses = len(course_ids)
    idx = {cid: i for i, cid in enumerate(course_ids)}
    ratings = np.zeros((n_users, n_courses), dtype=float)
    meta: list[dict] = []
    for u, arch in enumerate(archetypes):
        meta.append({"user_id": u, "label": arch["label"]})
        for j in range(n_courses):
            dom = courses_df.iloc[j]["domain"]
            modality = courses_df.iloc[j]["modality"]
            base = rng.uniform(2.2, 4.2)
            bump = arch["domain_weights"].get(dom, 0.0) * 0.35
            noise = rng.normal(0, 0.45)
            if modality == arch["preferred_modality"]:
                base += 0.2
            score = float(np.clip(base + bump + noise, 1.0, 5.0))
            if rng.random() < 0.42:
                score = 0.0
            ratings[u, j] = score
    mask = ratings > 0
    for u in range(n_users):
        viewed = np.where(mask[u])[0]
        if viewed.size == 0:
            ratings[u, idx["py_101"]] = rng.uniform(4.0, 5.0)
            continue
        boost = rng.choice(viewed, size=min(3, viewed.size), replace=False)
        ratings[u, boost] = np.clip(ratings[u, boost] + rng.uniform(0.2, 0.8, size=boost.size), 1.0, 5.0)
    return ratings, meta


def load_engine_data(seed: int = 42):
    rng = np.random.default_rng(seed)
    courses = generate_synthetic_catalog(rng)
    edges = prerequisite_edges()
    ratings, users = build_user_profiles(rng, courses)
    return courses, ratings, users, edges
