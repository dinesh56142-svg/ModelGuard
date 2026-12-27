import json
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# Environment-variable / Streamlit Secrets configuration
DEFAULT_API_URL = "http://127.0.0.1:8000"
try:
    API_URL = st.secrets.get(
        "MODELGUARD_API_URL", os.getenv("MODELGUARD_API_URL", DEFAULT_API_URL)
    ).rstrip("/")
except Exception:
    API_URL = os.getenv("MODELGUARD_API_URL", DEFAULT_API_URL).rstrip("/")

TEACHER_METRICS_PATH = "experiments/results/teacher_metrics.json"
COMPARISON_PATH = "experiments/results/extraction_comparison.csv"
SUMMARY_PATH = "experiments/results/extraction_summary.csv"
CLUSTERS_PATH = "experiments/results/session_clusters.csv"
LOG_PATH = "data/experiment_logs/api_requests.csv"

st.set_page_config(
    page_title="ModelGuard — AI Security Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom SOC Dark-Mode CSS
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f3d3e 100%);
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 0.98rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .kpi-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-top: 3px solid #10b981;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: left;
    }
    .kpi-card.blue { border-top-color: #38bdf8; }
    .kpi-card.amber { border-top-color: #f59e0b; }
    .kpi-card.red { border-top-color: #ef4444; }
    .kpi-label {
        color: #94a3b8;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        color: #f8fafc;
        font-size: 1.75rem;
        font-weight: 700;
        line-height: 1.1;
    }
    .kpi-delta {
        color: #10b981;
        font-size: 0.82rem;
        margin-top: 0.25rem;
    }
    .status-pill {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    .pill-on { background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid #059669; }
    .pill-off { background: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid #dc2626; }
    div[data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid #1f2937;
    }
    button[data-baseweb="tab"] {
        background: #111827;
        border-radius: 8px 8px 0 0;
        padding: 0.55rem 1.1rem;
        color: #94a3b8;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: #1e293b;
        color: #38bdf8;
        border-bottom: 2px solid #38bdf8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_card(label: str, value: str, delta: str = "", accent: str = ""):
    delta_html = f"<div class='kpi-delta'>{delta}</div>" if delta else ""
    st.markdown(
        f"""
        <div class='kpi-card {accent}'>
            <div class='kpi-label'>{label}</div>
            <div class='kpi-value'>{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.65)",
        font=dict(color="#e2e8f0", family="Inter, sans-serif"),
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="#1f2937")
    fig.update_yaxes(gridcolor="#1f2937")
    return fig


# Hero Banner
st.markdown(
    """
    <div class='hero-banner'>
        <h1 class='hero-title'>🛡️ ModelGuard — Security Command Center</h1>
        <p class='hero-subtitle'>
            Model Extraction Attack Simulation &amp; Hybrid Adaptive Defence (Rule-Based Policy + K-Means Behavioural Clustering)
            &nbsp;|&nbsp; Breast Cancer Wisconsin Dataset (569 samples, 30 features)
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Controls
with st.sidebar:
    st.markdown("### ⚡ Live API Controls")
    try:
        health = requests.get(f"{API_URL}/health", timeout=5).json()
        defence_on = health["defence_enabled"]
        pill_cls = "pill-on" if defence_on else "pill-off"
        pill_txt = "DEFENCE: ENABLED" if defence_on else "DEFENCE: DISABLED"
        st.markdown(f"<span class='status-pill {pill_cls}'>● {pill_txt}</span>", unsafe_allow_html=True)
        st.caption(f"FastAPI Online • {health['num_features']} features loaded")

        c1, c2 = st.columns(2)
        if c1.button("Enable", width="stretch"):
            requests.post(f"{API_URL}/defence/toggle", json={"enabled": True}, timeout=5)
            st.rerun()
        if c2.button("Disable", width="stretch"):
            requests.post(f"{API_URL}/defence/toggle", json={"enabled": False}, timeout=5)
            st.rerun()

        if st.button("Reset Session Counters", width="stretch"):
            requests.post(f"{API_URL}/defence/reset", timeout=5)
            st.success("Rolling windows reset.")
    except Exception:
        st.markdown("<span class='status-pill pill-off'>● API OFFLINE</span>", unsafe_allow_html=True)
        st.caption(f"Could not reach `{API_URL}`.")

    st.divider()
    st.markdown("### 📌 Project Architecture")
    st.markdown(
        "- **Teacher:** Logistic Regression (metrics loaded from `teacher_metrics.json`)\n"
        "- **Baseline:** Decision Tree (`max_depth=4`)\n"
        "- **Primary Defence:** Rolling-window rule scorer\n"
        "- **Secondary Signal:** K-Means (`k=3`)\n"
        "- **Split:** 50% Train / 25% Query / 25% Test"
    )

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Teacher Baseline (E1)",
    "⚔️ Attack vs. Defence (E2–E5)",
    "🧠 K-Means Risk Clusters",
    "📜 Live Request Logs",
])

with tab1:
    if os.path.exists(TEACHER_METRICS_PATH):
        with open(TEACHER_METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        p = metrics["primary_teacher"]
        dt = metrics["comparison_tree"]

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("Teacher Accuracy", f"{p['accuracy']:.2%}", f"+{(p['accuracy']-dt['accuracy'])*100:.2f}% vs Tree", "")
        with c2:
            kpi_card("Precision", f"{p['precision']:.2%}", "Malignant / Benign balance", "blue")
        with c3:
            kpi_card("Recall", f"{p['recall']:.2%}", "Low false-negative rate", "amber")
        with c4:
            kpi_card("F1-Score", f"{p['f1_score']:.2%}", "Held-out test set (143 rows)", "")

        st.write("")
        left, right = st.columns([1.3, 1])
        with left:
            comp_df = pd.DataFrame([p, dt])[["model", "accuracy", "precision", "recall", "f1_score"]]
            fig = px.bar(
                comp_df.melt(id_vars="model", var_name="Metric", value_name="Score"),
                x="Metric",
                y="Score",
                color="model",
                barmode="group",
                range_y=[0.88, 1.0],
                color_discrete_map={"LogisticRegression": "#38bdf8", "DecisionTree(max_depth=4)": "#64748b"},
                title="Logistic Regression vs. Decision Tree (max_depth=4)",
            )
            st.plotly_chart(style_plotly(fig), width="stretch")

        with right:
            cm = p["confusion_matrix"]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["Pred: Malignant (0)", "Pred: Benign (1)"],
                    y=["Actual: Malignant (0)", "Actual: Benign (1)"],
                    text=cm,
                    texttemplate="%{text}",
                    textfont={"size": 20},
                    colorscale="Tealgrn",
                    showscale=False,
                )
            )
            fig_cm.update_layout(title="Teacher Confusion Matrix (Held-Out Test)")
            st.plotly_chart(style_plotly(fig_cm), width="stretch")

        st.dataframe(comp_df, width="stretch", hide_index=True)
    else:
        st.info("Run `python src/teacher/train_teacher.py` first.")

with tab2:
    if os.path.exists(COMPARISON_PATH):
        df = pd.read_csv(COMPARISON_PATH)
        summary_df = pd.read_csv(SUMMARY_PATH) if os.path.exists(SUMMARY_PATH) else None

        if summary_df is not None and not summary_df.empty:
            off_140 = summary_df[(summary_df["mode"] == "defence_off") & (summary_df["budget"] == 140)]
            on_140 = summary_df[(summary_df["mode"] == "defence_on") & (summary_df["budget"] == 140)]
            c1, c2, c3, c4 = st.columns(4)

            if not on_140.empty and "benign_blocked_mean" in on_140.columns:
                benign_total_val = None
                if "benign_total" in df.columns:
                    bt = df[(df["mode"] == "defence_on") & (df["budget"] == 140)]["benign_total"].dropna()
                    if not bt.empty:
                        benign_total_val = float(bt.mean())
                benign_blk_mean = float(on_140["benign_blocked_mean"].iloc[0])
                if benign_total_val and benign_total_val > 0:
                    fp_pct = (benign_blk_mean / benign_total_val) * 100.0
                    with c1:
                        kpi_card("Benign Blocked (Mean)", f"{benign_blk_mean:.1f} / {benign_total_val:.0f}", f"{fp_pct:.1f}% false positive rate", "")
                else:
                    with c1:
                        kpi_card("Benign Blocked (Mean)", f"{benign_blk_mean:.1f}", "Benign total unavailable", "")
            else:
                with c1:
                    kpi_card("Benign Blocked (Mean)", "Unavailable", "Missing summary data", "")

            if not on_140.empty and "blocked_mean" in on_140.columns:
                blk_mean = float(on_140["blocked_mean"].iloc[0])
                blk_pct = (blk_mean / 140.0) * 100.0
                n_seeds = int(on_140["n_seeds"].iloc[0]) if "n_seeds" in on_140.columns else 0
                with c2:
                    kpi_card("Budget 140 Blocked", f"{blk_mean:.1f} / 140", f"{blk_pct:.1f}% halted ({n_seeds}-seed mean)", "red")
            else:
                with c2:
                    kpi_card("Budget 140 Blocked", "Unavailable", "Missing summary data", "red")

            if not off_140.empty and not on_140.empty:
                fid_drop = (float(off_140["fidelity_mean"].iloc[0]) - float(on_140["fidelity_mean"].iloc[0])) * 100.0
                acc_drop = (float(off_140["student_acc_mean"].iloc[0]) - float(on_140["student_acc_mean"].iloc[0])) * 100.0
                with c3:
                    kpi_card("Fidelity Reduction", f"-{fid_drop:.2f}%", "3-seed mean at budget 140", "amber")
                with c4:
                    kpi_card("Student Acc Drop", f"-{acc_drop:.2f}%", "3-seed mean at budget 140", "blue")
            else:
                with c3:
                    kpi_card("Fidelity Reduction", "Unavailable", "Missing budget 140 summary", "amber")
                with c4:
                    kpi_card("Student Acc Drop", "Unavailable", "Missing budget 140 summary", "blue")
        else:
            st.info("Aggregated summary (`experiments/results/extraction_summary.csv`) not found. Showing raw experiment data only.")

        st.write("")
        c1, c2 = st.columns(2)
        with c1:
            fig_fid = px.line(
                df,
                x="budget",
                y="teacher_student_fidelity",
                color="mode",
                markers=True,
                color_discrete_map={"defence_off": "#ef4444", "defence_on": "#10b981"},
                title="Teacher–Student Fidelity vs. Query Budget",
                labels={"budget": "Query Budget", "teacher_student_fidelity": "Fidelity"},
            )
            st.plotly_chart(style_plotly(fig_fid), width="stretch")
        with c2:
            fig_blk = px.bar(
                df,
                x="budget",
                y="blocked",
                color="mode",
                barmode="group",
                color_discrete_map={"defence_off": "#475569", "defence_on": "#ef4444"},
                title="Attack Queries Blocked by ModelGuard",
                labels={"budget": "Query Budget", "blocked": "Blocked Requests"},
            )
            st.plotly_chart(style_plotly(fig_blk), width="stretch")

        st.dataframe(df, width="stretch", hide_index=True)
    else:
        st.info("Run `python src/red_team/run_experiments.py` first.")

with tab3:
    if os.path.exists(CLUSTERS_PATH):
        cdf = pd.read_csv(CLUSTERS_PATH)
        c1, c2, c3 = st.columns(3)
        with c1:
            kpi_card("Low-Risk Sessions", str(int((cdf["cluster_risk_label"] == "low_risk").sum())), "Normal benign users", "")
        with c2:
            kpi_card("Medium-Risk Sessions", str(int((cdf["cluster_risk_label"] == "medium_risk").sum())), "Elevated burst rate", "amber")
        with c3:
            kpi_card("High-Risk Sessions", str(int((cdf["cluster_risk_label"] == "high_risk").sum())), "Sustained extraction", "red")

        st.write("")
        fig_k = px.scatter(
            cdf,
            x="request_count",
            y="max_rate",
            size="max_repetition" if cdf["max_repetition"].max() > 0 else None,
            color="cluster_risk_label",
            hover_data=["session_id", "source_type", "blocked_count"],
            title="Session Risk Clusters (Request Volume vs. Request Rate)",
            color_discrete_map={"low_risk": "#10b981", "medium_risk": "#f59e0b", "high_risk": "#ef4444"},
        )
        fig_k.update_traces(marker=dict(line=dict(width=1, color="#f8fafc")))
        st.plotly_chart(style_plotly(fig_k), width="stretch")
        st.dataframe(cdf, width="stretch", hide_index=True)
    else:
        st.info("Run `python src/blue_team/kmeans_clustering.py` first.")

with tab4:
    ldf = None
    log_source = "Live Render API"
    try:
        resp = requests.get(f"{API_URL}/logs?limit=200", timeout=5)
        if resp.ok:
            recent = resp.json().get("recent", [])
            if recent:
                ldf = pd.DataFrame(recent)
                if "allowed" in ldf.columns:
                    ldf["allowed"] = ldf["allowed"].astype(str).str.lower().isin(["true", "1", "yes"])
    except Exception:
        pass

    if ldf is None and os.path.exists(LOG_PATH):
        ldf = pd.read_csv(LOG_PATH)
        log_source = "Local api_requests.csv"

    if ldf is not None and not ldf.empty:
        c1, c2, c3 = st.columns(3)
        with c1:
            kpi_card("Total Logged Requests", str(len(ldf)), f"Source: {log_source}", "blue")
        with c2:
            kpi_card("Blocked Requests", str(int((~ldf["allowed"].astype(bool)).sum())), "Halted inline", "red")
        with c3:
            kpi_card("High-Risk Events", str(int((ldf["risk_category"] == "high").sum())), "Risk score ≥ 0.70", "amber")

        st.write("")
        fcol1, fcol2 = st.columns([1, 2])
        with fcol1:
            risk_filter = st.multiselect(
                "Filter by risk category",
                options=sorted(ldf["risk_category"].dropna().unique().tolist()),
                default=sorted(ldf["risk_category"].dropna().unique().tolist()),
            )
        filtered = ldf[ldf["risk_category"].isin(risk_filter)] if risk_filter else ldf
        st.dataframe(filtered.tail(100).iloc[::-1], width="stretch", hide_index=True)
    else:
        st.info("No API logs found yet. Send a prediction request to `/predict` on Render to see live logs here.")
@st.fragment(run_every="3s")
def render_live_logs():
    ldf = None
    log_source = "Live Render API"
    try:
        resp = requests.get(f"{API_URL}/logs?limit=200", timeout=5)
        if resp.ok:
            recent = resp.json().get("recent", [])
            if recent:
                ldf = pd.DataFrame(recent)
                if "allowed" in ldf.columns:
                    ldf["allowed"] = ldf["allowed"].astype(str).str.lower().isin(["true", "1", "yes"])
    except Exception:
        pass

    if ldf is None and os.path.exists(LOG_PATH):
        ldf = pd.read_csv(LOG_PATH)
        log_source = "Local api_requests.csv"

    if ldf is not None and not ldf.empty:
        c1, c2, c3 = st.columns(3)
        with c1:
            kpi_card("Total Logged Requests", str(len(ldf)), f"Source: {log_source}", "blue")
        with c2:
            kpi_card("Blocked Requests", str(int((~ldf["allowed"].astype(bool)).sum())), "Halted inline", "red")
        with c3:
            kpi_card("High-Risk Events", str(int((ldf["risk_category"] == "high").sum())), "Risk score ≥ 0.70", "amber")

        st.write("")
        fcol1, fcol2 = st.columns([1, 2])
        with fcol1:
            risk_filter = st.multiselect(
                "Filter by risk category",
                options=sorted(ldf["risk_category"].dropna().unique().tolist()),
                default=sorted(ldf["risk_category"].dropna().unique().tolist()),
            )
        filtered = ldf[ldf["risk_category"].isin(risk_filter)] if risk_filter else ldf
        st.dataframe(filtered.tail(100).iloc[::-1], width="stretch", hide_index=True)
    else:
        st.info("No API logs found yet. Send a prediction request to `/predict` on Render to see live logs here.")

with tab4:
    render_live_logs()
