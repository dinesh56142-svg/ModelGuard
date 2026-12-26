import os
import json
import sqlite3
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="ModelGuard Research Dashboard", layout="wide")

DB_PATH = "logs/modelguard.db"

@st.cache_data(ttl=5)
def load_json(path):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return None

@st.cache_data(ttl=5)
def load_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

@st.cache_data(ttl=5)
def load_sql_table(table_name):
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(f"SELECT * FROM {table_name} ORDER BY timestamp DESC", conn)
    conn.close()
    return df

st.title("🛡️ ModelGuard: ML Model Extraction Simulation & Adaptive API Defense")
st.caption("Controlled NLP Security Prototype | AG News 4-Class Classifier | Red Team vs. Blue Team Evaluation")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Teacher & Data Overview",
    "2. Extraction & Fidelity Analysis (RQ1)",
    "3. Blue Team Security Monitoring (RQ2)",
    "4. Protected vs. Unprotected Trade-Offs (RQ3)"
])

# ---------------------------------------------------------
# TAB 1: TEACHER & DATA OVERVIEW
# ---------------------------------------------------------
with tab1:
    st.subheader("Target Classifier & Data Partitioning Protocol")
    manifest = load_json("data/data_manifest.json")
    teacher_metrics = load_json("results/teacher_metrics.json")

    if manifest and teacher_metrics:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Teacher Train Split", f"{manifest['splits']['teacher_train']:,}")
        col2.metric("Red Team Query Pool", f"{manifest['splits']['query_pool']:,}")
        col3.metric("Held-Out Fidelity Eval", f"{manifest['splits']['fidelity_eval']:,}")
        col4.metric("Benign Traffic Pool", f"{manifest['splits']['benign_pool']:,}")

        st.markdown("---")
        st.subheader("Teacher Model Benchmarking (AG News 4-Class)")
        t_df = pd.DataFrame([
            {
                "Model": "Baseline Teacher (TF-IDF + Multinomial NB)",
                "Ground-Truth Accuracy": teacher_metrics["baseline_teacher_nb"]["accuracy"],
                "Macro F1": teacher_metrics["baseline_teacher_nb"]["macro_f1"],
            },
            {
                "Model": "Primary Teacher API (TF-IDF + Logistic Regression)",
                "Ground-Truth Accuracy": teacher_metrics["primary_teacher_logreg"]["accuracy"],
                "Macro F1": teacher_metrics["primary_teacher_logreg"]["macro_f1"],
            }
        ])
        st.dataframe(t_df, use_container_width=True, hide_index=True)

        fig_t = px.bar(
            t_df.melt(id_vars="Model", var_name="Metric", value_name="Score"),
            x="Model", y="Score", color="Metric", barmode="group",
            range_y=[0.7, 1.0], text_auto=".4f",
            title="Teacher Model Performance on Held-Out Evaluation Set"
        )
        st.plotly_chart(fig_t, use_container_width=True)
    else:
        st.warning("Run Phase 1 scripts (`prepare_data.py` and `train_teacher.py`) to populate Teacher metrics.")

# ---------------------------------------------------------
# TAB 2: EXTRACTION & FIDELITY ANALYSIS (RQ1)
# ---------------------------------------------------------
with tab2:
    st.subheader("RQ1: Query Strategy Comparison (Unprotected Baseline)")
    unprot_df = load_csv("results/unprotected_experiments.csv")

    if unprot_df is not None:
        c1, c2 = st.columns(2)
        with c1:
            fig_fid = px.line(
                unprot_df, x="query_budget", y="student_logreg_fidelity",
                color="strategy", markers=True,
                title="Teacher-Student Fidelity vs. Query Budget",
                labels={"query_budget": "Query Budget", "student_logreg_fidelity": "Fidelity (Agreement with Teacher)"}
            )
            fig_fid.update_yaxes(range=[0.2, 1.0])
            st.plotly_chart(fig_fid, use_container_width=True)

        with c2:
            fig_acc = px.line(
                unprot_df, x="query_budget", y="student_logreg_accuracy",
                color="strategy", markers=True,
                title="Student Ground-Truth Accuracy vs. Query Budget",
                labels={"query_budget": "Query Budget", "student_logreg_accuracy": "Ground-Truth Accuracy"}
            )
            fig_acc.update_yaxes(range=[0.2, 1.0])
            st.plotly_chart(fig_acc, use_container_width=True)

        st.markdown("### Detailed Unprotected Extraction Results")
        st.dataframe(unprot_df, use_container_width=True, hide_index=True)
    else:
        st.warning("Run `run_extraction.py --mode unprotected` to view extraction curves.")

# ---------------------------------------------------------
# TAB 3: BLUE TEAM SECURITY MONITORING (RQ2)
# ---------------------------------------------------------
with tab3:
    st.subheader("RQ2: Behavioural Detection & Security Event Logs")
    def_metrics = load_json("results/defence_metrics.json")
    sec_df = load_sql_table("security_events")
    req_df = load_sql_table("request_logs")

    if def_metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Detection Precision", f"{def_metrics['detection_precision']:.2%}")
        m2.metric("Detection Recall", f"{def_metrics['detection_recall']:.2%}")
        m3.metric("Detection F1-Score", f"{def_metrics['detection_f1']:.2%}")
        m4.metric("Benign False-Positive Rate", f"{def_metrics['false_positive_rate']:.2%}")

    if not req_df.empty:
        st.markdown("---")
        col_a, col_b = st.columns(2)
        with col_a:
            status_counts = req_df.groupby(["client_type", "blocked"]).size().reset_index(name="count")
            status_counts["status"] = status_counts["blocked"].map({0: "Allowed (200 OK)", 1: "Blocked (429)"})
            fig_req = px.bar(
                status_counts, x="client_type", y="count", color="status", barmode="group",
                title="Logged API Requests by Client Type & Defence Action"
            )
            st.plotly_chart(fig_req, use_container_width=True)

        with col_b:
            if not sec_df.empty:
                det_counts = sec_df["detector"].value_counts().reset_index()
                det_counts.columns = ["Detector Layer", "Alerts Triggered"]
                fig_det = px.pie(det_counts, names="Detector Layer", values="Alerts Triggered", title="Security Alerts by Defence Layer")
                st.plotly_chart(fig_det, use_container_width=True)

    st.markdown("### Recent Security Events (SQLite `security_events`)")
    if not sec_df.empty:
        st.dataframe(sec_df.head(50), use_container_width=True, hide_index=True)
    else:
        st.info("No security events logged yet. Run `evaluate_defence.py` or protected extraction.")

# ---------------------------------------------------------
# TAB 4: PROTECTED VS UNPROTECTED TRADE-OFFS (RQ3)
# ---------------------------------------------------------
with tab4:
    st.subheader("RQ3: Extraction Mitigation vs. Legitimate User Impact")
    unprot_df = load_csv("results/unprotected_experiments.csv")
    prot_df = load_csv("results/protected_experiments.csv")
    def_metrics = load_json("results/defence_metrics.json")

    if def_metrics:
        k1, k2, k3 = st.columns(3)
        k1.metric("Legitimate Request Success Rate", f"{def_metrics['legitimate_request_success_rate']:.2%}")
        k2.metric("Benign False-Positive Rate", f"{def_metrics['false_positive_rate']:.2%}")
        k3.metric("Defence Latency Overhead", f"+{def_metrics['latency_overhead_ms']:.3f} ms")

    if unprot_df is not None and prot_df is not None:
        combined = pd.concat([unprot_df, prot_df], ignore_index=True)
        combined["label"] = combined["condition"].str.capitalize() + " - " + combined["strategy"].str.capitalize()

        fig_comp = px.line(
            combined, x="query_budget", y="student_logreg_fidelity",
            color="label", markers=True,
            title="Extraction Fidelity: Unprotected vs. Protected API Mode",
            labels={"query_budget": "Attempted Query Budget", "student_logreg_fidelity": "Achieved Student Fidelity"}
        )
        fig_comp.update_yaxes(range=[0.0, 1.0])
        st.plotly_chart(fig_comp, use_container_width=True)

        st.markdown("### Protected Mode Extraction Table")
        st.dataframe(prot_df, use_container_width=True, hide_index=True)
    else:
        st.warning("Run both `--mode unprotected` and `--mode protected` extraction scripts to view side-by-side comparisons.")