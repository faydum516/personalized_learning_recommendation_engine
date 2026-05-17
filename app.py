import numpy as np
import pandas as pd
import streamlit as st

from recommender.engine import ConstraintProfile, RecommendationEngine
from recommender.eval import cohort_metrics, latent_reconstruction_error, leave_one_out_hit_rate

st.set_page_config(page_title="Learning Recommendation Engine", layout="wide", initial_sidebar_state="expanded")

st.title("Personalized learning recommendation engine")
st.caption(
    "Hybrid stack: prerequisite DAG · TF-IDF content · shrinkage user–user CF · truncated SVD · popularity prior · MMR diversification."
)


@st.cache_resource
def get_engine(seed: int) -> RecommendationEngine:
    return RecommendationEngine(seed=seed)


def rank_kwargs_from_sidebar() -> dict:
    return {
        "content_weight": st.session_state["w_content"],
        "collab_weight": st.session_state["w_collab"],
        "latent_weight": st.session_state["w_latent"],
        "popularity_weight": st.session_state["w_pop"],
        "k_neighbors": st.session_state["k_neighbors"],
        "latent_components": st.session_state["latent_k"],
        "mmr_lambda": st.session_state["mmr_lambda"],
        "top_n": st.session_state["top_n"],
    }


def build_constraints(engine: RecommendationEngine) -> ConstraintProfile:
    modal_opts = sorted(engine.courses_df["modality"].unique())
    pick = st.session_state.get("pick_modal", modal_opts)
    return ConstraintProfile(
        max_duration_h=float(st.session_state["max_hours"]) if st.session_state["use_hours"] else None,
        min_difficulty=int(st.session_state["min_diff"]) if st.session_state["use_diff"] else None,
        max_difficulty=int(st.session_state["max_diff"]) if st.session_state["use_diff"] else None,
        allowed_modalities=set(pick) if len(pick) != len(modal_opts) else None,
        forbid_seen=st.session_state["forbid_seen"],
        prerequisite_strict=st.session_state["prereq_strict"],
    )


with st.sidebar:
    st.header("Global")
    seed = st.number_input("Random seed", min_value=0, value=42, step=1)
    engine = get_engine(int(seed))
    st.metric("Catalog size", len(engine.courses_df))
    st.metric("Cohorts", len(engine.user_meta))
    st.metric("Observed ratings", int(np.count_nonzero(engine.ratings)))

    st.header("Hybrid fusion")
    st.session_state["w_content"] = st.slider("Content weight", 0.0, 1.0, 0.35, 0.05)
    st.session_state["w_collab"] = st.slider("Collaborative weight", 0.0, 1.0, 0.35, 0.05)
    st.session_state["w_latent"] = st.slider("Latent (SVD) weight", 0.0, 1.0, 0.20, 0.05)
    st.session_state["w_pop"] = st.slider("Popularity weight", 0.0, 1.0, 0.10, 0.05)
    st.session_state["k_neighbors"] = st.slider("kNN neighbors", 2, 7, 5)
    st.session_state["latent_k"] = st.slider("SVD components", 3, 16, 8)
    st.session_state["mmr_lambda"] = st.slider("MMR λ (relevance ↔ diversity)", 0.1, 0.95, 0.65, 0.05)
    st.session_state["top_n"] = st.slider("List length", 3, 16, 8)

    st.header("Hard constraints")
    st.session_state["use_hours"] = st.checkbox("Cap duration", value=False)
    st.session_state["max_hours"] = st.number_input("Max hours", 4, 120, 24, 2)
    st.session_state["use_diff"] = st.checkbox("Difficulty band", value=False)
    st.session_state["min_diff"] = st.slider("Min difficulty", 1, 5, 2)
    st.session_state["max_diff"] = st.slider("Max difficulty", 1, 5, 5)
    modal_opts = sorted(engine.courses_df["modality"].unique())
    st.session_state["pick_modal"] = st.multiselect("Modalities", modal_opts, default=modal_opts)
    st.session_state["forbid_seen"] = st.toggle("Hide seen courses", value=True)
    st.session_state["prereq_strict"] = st.toggle("Enforce prerequisites", value=True)

user_options = [f"{m['user_id']}: {m['label']}" for m in engine.user_meta]
user_label = st.selectbox("Learner archetype", user_options, key="user_pick")
user_id = int(user_label.split(":")[0])

tab_hybrid, tab_signals, tab_content, tab_graph, tab_metrics = st.tabs(
    ["Hybrid recommender", "Signal breakdown", "Content similarity", "Prerequisite graph", "Evaluation metrics"]
)

rk = rank_kwargs_from_sidebar()
constraints = build_constraints(engine)

with tab_hybrid:
    hist = engine.user_rating_vector_dict(user_id)
    df_hist = pd.DataFrame([{"course_id": k, "rating": v} for k, v in hist.items() if v > 0]).sort_values("rating", ascending=False)
    merged_hist = engine.courses_df.merge(df_hist, on="course_id")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Rated courses", len(df_hist))
    with c2:
        st.metric("High ratings (≥4★)", int((df_hist["rating"] >= 4).sum()) if len(df_hist) else 0)
    with c3:
        st.metric("Global mean rating", f"{engine._global_mean:.2f}")

    st.dataframe(merged_hist[["course_id", "title", "domain", "rating"]], use_container_width=True, height=200)

    if st.session_state.get("rec_user") != user_id:
        st.session_state.pop("rec_df", None)
        st.session_state.pop("diag", None)

    if st.button("Generate hybrid recommendations", type="primary"):
        rec_df, diag = engine.rank_for_user(user_id, constraints=constraints, **rk)
        st.session_state["rec_df"] = rec_df
        st.session_state["diag"] = diag
        st.session_state["rec_user"] = user_id

    if "rec_df" in st.session_state and st.session_state.get("rec_user") == user_id:
        rec_df = st.session_state["rec_df"]
        diag = st.session_state["diag"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Candidates after filters", diag["candidate_pool"])
        m2.metric("Feasible (DAG)", diag["feasible_pool"])
        m3.metric("Returned", len(rec_df))
        w = diag["normalized_weights"]
        m4.metric("Weight sum", f"{sum(w.values()):.2f}")

        st.caption(f"Content anchors: `{', '.join(diag['anchors'])}`")

        display = rec_df.copy()
        display["explanation"] = [engine.explain_recommendation(cid, diag) for cid in display["course_id"]]
        st.dataframe(
            display[
                [
                    "title",
                    "domain",
                    "difficulty",
                    "duration_h",
                    "modality",
                    "fused_rank_score",
                    "mmr_score",
                    "content_contribution",
                    "collab_contribution",
                    "latent_contribution",
                    "popularity_contribution",
                    "explanation",
                ]
            ],
            use_container_width=True,
            height=360,
        )

        contrib_cols = ["content_contribution", "collab_contribution", "latent_contribution", "popularity_contribution"]
        st.subheader("Attribution (weighted components)")
        st.bar_chart(display.set_index("title")[contrib_cols])

        st.subheader("Per-item explanations")
        for _, row in display.iterrows():
            with st.expander(f"{row['title']} · score {row['fused_rank_score']:.3f}"):
                st.write(row["explanation"])
                sig = diag["raw_signals"][row["course_id"]]
                st.json(
                    {
                        "normalized_signals": sig,
                        "weighted_contributions": {
                            "content": row["content_contribution"],
                            "collab": row["collab_contribution"],
                            "latent": row["latent_contribution"],
                            "popularity": row["popularity_contribution"],
                        },
                    }
                )

        st.subheader("Collaborative neighbors")
        neigh = pd.DataFrame(diag["neighbor_accounts"])
        if not neigh.empty:
            st.dataframe(neigh, use_container_width=True)
    else:
        st.info("Click **Generate hybrid recommendations** to run the pipeline.")

with tab_signals:
    st.subheader("Per-course normalized signals (before fusion)")
    sig_df = engine.signal_frame_for_user(
        user_id,
        latent_components=st.session_state["latent_k"],
        k_neighbors=st.session_state["k_neighbors"],
    )
    sig_df = sig_df.merge(engine.courses_df[["course_id", "title", "domain"]], on="course_id")
    sig_df["fused_preview"] = (
        st.session_state["w_content"] * sig_df["content_norm"]
        + st.session_state["w_collab"] * sig_df["collab_norm"]
        + st.session_state["w_latent"] * sig_df["latent_norm"]
        + st.session_state["w_pop"] * sig_df["pop_norm"]
    ) / max(
        st.session_state["w_content"]
        + st.session_state["w_collab"]
        + st.session_state["w_latent"]
        + st.session_state["w_pop"],
        1e-9,
    )
    st.dataframe(sig_df.sort_values("fused_preview", ascending=False).head(20), use_container_width=True)
    st.line_chart(sig_df.set_index("title")[["content_norm", "collab_norm", "latent_norm", "pop_norm"]].head(12))

with tab_content:
    st.subheader("TF-IDF item–item similarity")
    course_pick = st.selectbox("Seed course", engine.courses_df["course_id"], key="content_seed")
    meta_row = engine.courses_df.loc[engine.courses_df["course_id"] == course_pick].iloc[0]
    st.write(f"**{meta_row['title']}** · domain `{meta_row['domain']}` · {meta_row['synopsis']}")
    nearest = engine.similar_courses_content(course_pick, top_n=12)
    st.dataframe(nearest, use_container_width=True)

with tab_graph:
    st.subheader("Prerequisite DAG")
    edges = pd.DataFrame(engine.prereq_edges, columns=["prerequisite_id", "dependent_id"])
    labeled = (
        edges.merge(engine.courses_df[["course_id", "title"]], left_on="prerequisite_id", right_on="course_id")
        .rename(columns={"title": "prerequisite"})
        .drop(columns=["course_id"])
        .merge(engine.courses_df[["course_id", "title"]], left_on="dependent_id", right_on="course_id")
        .rename(columns={"title": "dependent"})
        .drop(columns=["course_id"])
    )
    sel = st.selectbox("Target course", sorted(labeled["dependent_id"].unique()), key="graph_sel")
    reqs = labeled[labeled["dependent_id"] == sel][["prerequisite_id", "prerequisite"]]
    st.write("Immediate prerequisites")
    st.dataframe(reqs.rename(columns={"prerequisite_id": "course_id"}), use_container_width=True)
    st.dataframe(labeled, use_container_width=True, height=320)

with tab_metrics:
    st.subheader("Offline evaluation (synthetic cohorts)")
    if st.button("Run cohort evaluation", type="primary"):
        with st.spinner("Leave-one-out + diversity across archetypes…"):
            metrics_df = cohort_metrics(engine, constraints=constraints, **rk)
            rmse = latent_reconstruction_error(engine, n_components=st.session_state["latent_k"])
            loo_user = leave_one_out_hit_rate(engine, user_id, constraints=constraints, **rk)
        st.session_state["metrics_df"] = metrics_df
        st.session_state["rmse"] = rmse
        st.session_state["loo_user"] = loo_user

    if "metrics_df" in st.session_state:
        metrics_df = st.session_state["metrics_df"]
        loo_user = st.session_state["loo_user"]
        rmse = st.session_state["rmse"]

        a, b, c, d = st.columns(4)
        a.metric("Latent RMSE (observed)", f"{rmse:.3f}")
        b.metric(f"LOO hit@{st.session_state['top_n']} (selected user)", f"{loo_user['hit_rate']:.0%}" if loo_user["trials"] else "n/a")
        c.metric("Mean LOO hit rank", f"{loo_user['mean_rank']:.1f}" if loo_user["trials"] and not np.isnan(loo_user["mean_rank"]) else "n/a")
        d.metric("Cohort mean hit rate", f"{metrics_df['loo_hit_rate'].mean():.0%}")

        st.dataframe(metrics_df, use_container_width=True)
        st.bar_chart(metrics_df.set_index("archetype")[["loo_hit_rate", "intra_list_diversity", "domain_coverage"]])

        st.caption(
            "LOO hides each ≥4★ course, re-runs the hybrid ranker, and checks top-N recovery. "
            "Diversity is mean pairwise dissimilarity in the recommended set."
        )

    with st.expander("Rating matrix vs SVD reconstruction"):
        r = engine.ratings
        latent = engine.latent_matrix(n_components=st.session_state["latent_k"])
        idx = [m["label"] for m in engine.user_meta]
        cols = engine.courses_df["course_id"]
        lc1, lc2 = st.columns(2)
        with lc1:
            st.write("Observed")
            st.dataframe(pd.DataFrame(r, index=idx, columns=cols), use_container_width=True)
        with lc2:
            st.write("Reconstructed")
            st.dataframe(pd.DataFrame(latent, index=idx, columns=cols), use_container_width=True)
