import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


DEFAULT_API_URL = "http://127.0.0.1:8000"
try:
    API_URL = st.secrets.get(
        "MODELGUARD_API_URL", os.getenv("MODELGUARD_API_URL", DEFAULT_API_URL)
    ).rstrip("/")
except Exception:
    API_URL = os.getenv("MODELGUARD_API_URL", DEFAULT_API_URL).rstrip("/")

REPO_ROOT = Path(__file__).resolve().parents[1]
TEACHER_METRICS_PATH = REPO_ROOT / "experiments/results/teacher_metrics.json"
COMPARISON_PATH = REPO_ROOT / "experiments/results/extraction_comparison.csv"
SUMMARY_PATH = REPO_ROOT / "experiments/results/extraction_summary.csv"
CLUSTERS_PATH = REPO_ROOT / "experiments/results/session_clusters.csv"
LOG_PATH = REPO_ROOT / "data/experiment_logs/api_requests.csv"

COLORS = {
    "allow": "#16a34a",
    "monitor": "#d97706",
    "block": "#dc2626",
    "accent": "#2563eb",
    "muted": "#94a3b8",
}

st.set_page_config(
    page_title="ModelGuard",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    .stApp { background: #090909; color: #f2f2f2; }
    .block-container { max-width: 1400px; padding-top: 1rem; }
    [data-testid="stHeader"] { background: #090909; }
    [data-testid="stSidebar"] { background: #111111; border-right: 2px solid #343434; }
    [data-testid="stSidebar"] .block-container { padding-top: 1.1rem; }
    h1, h2, h3, p, span, label, div { font-family: "IBM Plex Mono", "SFMono-Regular", Consolas, monospace; }
    h1 { color: #ffffff !important; font-size: 2.15rem !important; font-weight: 800 !important; letter-spacing: -.055em; text-transform: uppercase; margin-bottom: 1.35rem !important; }
    h2, h3 { color: #ffffff !important; font-weight: 750 !important; letter-spacing: -.025em; }
    [data-testid="stMetric"] {
        background: #111111;
        border: 1px solid #3a3a3a;
        border-radius: 8px;
        padding: .85rem 1rem;
        box-shadow: none;
    }
    [data-testid="stMetricLabel"] { color: #a8a8a8 !important; text-transform: uppercase; }
    [data-testid="stMetricValue"] { color: #d8ff3e !important; font-weight: 800; }
    [data-baseweb="tab-list"] { border-bottom: 2px solid #3a3a3a; gap: 0; }
    [data-baseweb="tab"] { height: 2.55rem; color: #a8a8a8; border-radius: 6px 6px 0 0; }
    [data-baseweb="tab"][aria-selected="true"] { color: #090909; background: #d8ff3e; border-bottom: 2px solid #d8ff3e; }
    .stCaption { color: #a8a8a8 !important; }
    [data-testid="stDataFrame"] { border: 1px solid #3a3a3a; border-radius: 8px; overflow: hidden; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #111111;
        border: 1px solid #3a3a3a !important;
        border-radius: 8px;
        padding: .5rem .65rem .25rem;
    }
    div.stButton > button {
        border: 1px solid #5a5a5a;
        background: #111111;
        color: #f2f2f2;
        border-radius: 6px;
        font-family: "IBM Plex Mono", monospace;
    }
    div.stButton > button:hover { border-color: #d8ff3e; color: #d8ff3e; }
    hr { border-color: #3a3a3a; }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_plot(fig, title=None):
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=15, color="#ffffff")),
        paper_bgcolor="#111111",
        plot_bgcolor="#111111",
        font=dict(family="IBM Plex Mono, monospace", color="#bdbdbd", size=11),
        margin=dict(l=54, r=22, t=55, b=42),
        autosize=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1,
            bgcolor="rgba(17,17,17,0)",
            font=dict(size=10),
            itemsizing="constant",
        ),
        hoverlabel=dict(bgcolor="#111111", bordercolor="#d8ff3e", font_color="#ffffff"),
    )
    fig.update_xaxes(
        gridcolor="#343434",
        griddash="dot",
        zeroline=False,
        linecolor="#5a5a5a",
        tickfont=dict(size=10, color="#8b98a8"),
        title_font=dict(size=11, color="#b8c2cf"),
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor="#343434",
        griddash="dot",
        zeroline=False,
        linecolor="#5a5a5a",
        tickfont=dict(size=10, color="#8b98a8"),
        title_font=dict(size=11, color="#b8c2cf"),
        automargin=True,
    )
    for trace in fig.data:
        if isinstance(trace, go.Bar):
            trace.update(marker=dict(line=dict(width=0)))
        elif isinstance(trace, go.Scatter):
            if trace.mode and "lines" in trace.mode:
                trace.update(line=dict(width=2.25), marker=dict(size=5, line=dict(width=0)))
            if trace.fill:
                trace.update(fillcolor="rgba(76,141,255,0.12)")
    return fig


def numeric_series(df, column):
    if column not in df.columns:
        return pd.Series([0.0] * len(df), index=df.index)
    return pd.to_numeric(df[column], errors="coerce").fillna(0.0)


def load_live_logs():
    try:
        response = requests.get(f"{API_URL}/logs?limit=500", timeout=5)
        if response.ok:
            payload = response.json()
            recent = payload.get("recent", []) if isinstance(payload, dict) else []
            if recent:
                df = pd.DataFrame(recent)
                df.attrs["total_logs"] = payload.get("total_logs", len(df))
                return normalize_logs(df), "API"
    except Exception:
        pass

    if LOG_PATH.exists():
        try:
            df = pd.read_csv(LOG_PATH)
            if not df.empty:
                return normalize_logs(df.tail(500)), "local CSV fallback"
        except Exception:
            pass
    return pd.DataFrame(), "local CSV fallback"


def normalize_logs(df):
    df = df.copy()
    if "request_count" not in df.columns:
        df["request_count"] = 0
    if "reason" not in df.columns:
        df["reason"] = ""
    if "request_rate_per_sec" not in df.columns:
        df["request_rate_per_sec"] = 0.0

    if "defence_action" not in df.columns:
        df["defence_action"] = "allow"
    df["defence_action"] = df["defence_action"].astype(str).str.lower()
    df["defence_action"] = df["defence_action"].replace({
        "temporary_block": "block",
        "blocked": "block",
    })
    df.loc[~df["defence_action"].isin(["allow", "monitor", "block"]), "defence_action"] = "allow"

    if "defence_enabled" in df.columns:
        enabled = df["defence_enabled"].astype(str).str.lower().isin(["true", "1", "yes"])
        disabled_mask = ~enabled
        df.loc[disabled_mask, "defence_action"] = "allow"
        df.loc[disabled_mask, "allowed"] = True

    request_counts = pd.to_numeric(df["request_count"], errors="coerce").fillna(0)
    request_rates = pd.to_numeric(df["request_rate_per_sec"], errors="coerce").fillna(0)
    reasons = df["reason"].fillna("").astype(str).str.lower()
    enabled_mask = pd.Series(True, index=df.index)
    if "defence_enabled" in df.columns:
        enabled_mask = df["defence_enabled"].astype(str).str.lower().isin(["true", "1", "yes"])
    repeated_ratios = pd.to_numeric(df.get("repeated_query_ratio", 0), errors="coerce").fillna(0)
    repetition_mask = (request_counts > 5) & (
        reasons.str.contains("high_repetition") | (repeated_ratios >= 0.40)
    )
    monitor_mask = (
        (request_counts >= 5)
        & (request_counts <= 10)
        & (request_rates < 1.0)
    ) | repetition_mask
    block_mask = (request_counts >= 10) & (request_rates < 1.0)
    low_mask = request_counts < 5
    df.loc[enabled_mask & low_mask, "defence_action"] = "allow"
    df.loc[enabled_mask & low_mask, "allowed"] = True
    df.loc[enabled_mask & ~low_mask & block_mask, "defence_action"] = "block"
    df.loc[enabled_mask & ~low_mask & block_mask, "allowed"] = False
    df.loc[enabled_mask & ~low_mask & monitor_mask & ~block_mask, "defence_action"] = "monitor"
    df.loc[enabled_mask & ~low_mask & monitor_mask & ~block_mask, "allowed"] = False

    df["risk_category"] = df["defence_action"].map({
        "allow": "low",
        "monitor": "medium",
        "block": "high",
    }).fillna("low")

    if "session_id" not in df.columns:
        df["session_id"] = "unknown"
    df["session_id"] = df["session_id"].fillna("unknown").astype(str)
    return df


def live_counts(df):
    actions = df["defence_action"].value_counts() if "defence_action" in df.columns else pd.Series(dtype=int)
    return {action: int(actions.get(action, 0)) for action in ("allow", "monitor", "block")}


def status_health():
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.ok:
            return response.json(), True
    except Exception:
        pass
    return {}, False


with st.sidebar:
    st.markdown("### Live API Controls")
    health, api_online = status_health()
    if api_online:
        enabled = bool(health.get("defence_enabled", False))
        dot = "●" if enabled else "○"
        st.markdown(f"{dot} {'Defence enabled' if enabled else 'Defence disabled'}")
    else:
        st.markdown("● API offline")

    c1, c2 = st.columns(2)
    if c1.button("Enable", use_container_width=True):
        try:
            requests.post(f"{API_URL}/defence/toggle", json={"enabled": True}, timeout=5)
            st.rerun()
        except Exception:
            st.error("API request failed")
    if c2.button("Disable", use_container_width=True):
        try:
            requests.post(f"{API_URL}/defence/toggle", json={"enabled": False}, timeout=5)
            st.rerun()
        except Exception:
            st.error("API request failed")
    if st.button("Reset Session Counters", use_container_width=True):
        try:
            requests.post(f"{API_URL}/defence/reset", timeout=5)
            st.rerun()
        except Exception:
            st.error("API request failed")


st.title("ModelGuard")


@st.fragment(run_every="3s")
def render_dashboard():
    live_logs, log_source = load_live_logs()
    if "source_type" not in live_logs.columns and not live_logs.empty:
        live_logs["source_type"] = "unknown"
    if "source_type" in live_logs.columns:
        live_logs["source_type"] = live_logs["source_type"].fillna("unknown").astype(str)

    with st.container(border=True):
        controls = st.columns([3, 1])
        action_options = ["allow", "monitor", "block"]
        with controls[0]:
            action_filter = st.multiselect(
                "Defence action", action_options, default=[], key="live_action_filter",
                placeholder="All actions",
            )
        with controls[1]:
            st.write("")
            if st.button("Reset", use_container_width=True, help="Clear all live filters"):
                st.session_state.pop("live_action_filter", None)
                st.rerun()

    filtered_logs = live_logs.copy()
    if action_filter:
        filtered_logs = filtered_logs[filtered_logs["defence_action"].isin(action_filter)]
    st.caption(f"Live view • source: {log_source} • {len(filtered_logs)} matching requests • refreshes every 3 seconds")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Overview",
        "Attack vs Defence",
        "K-Means Risk Clusters",
        "Live Request Logs",
    ])

    with tab1:
        if TEACHER_METRICS_PATH.exists():
            with open(TEACHER_METRICS_PATH, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            primary = metrics["primary_teacher"]
            tree = metrics["comparison_tree"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Teacher accuracy", f"{primary['accuracy']:.2%}")
            c2.metric("Precision", f"{primary['precision']:.2%}")
            c3.metric("Recall", f"{primary['recall']:.2%}")
            c4.metric("F1-score", f"{primary['f1_score']:.2%}")

            left, right = st.columns([1.25, 1])
            with left:
                comparison = pd.DataFrame([primary, tree])[["model", "accuracy", "precision", "recall", "f1_score"]]
                fig = px.bar(
                    comparison.melt(id_vars="model", var_name="Metric", value_name="Score"),
                    x="Metric", y="Score", color="model", barmode="group",
                    range_y=[0.88, 1.0],
                    color_discrete_map={"LogisticRegression": COLORS["accent"], "DecisionTree(max_depth=4)": COLORS["muted"]},
                )
                st.plotly_chart(style_plot(fig, "Teacher and baseline metrics"), use_container_width=True)
                st.caption("Compares held-out teacher and baseline metrics. Higher bars indicate better test performance.")

            with right:
                cm = primary["confusion_matrix"]
                fig_cm = go.Figure(go.Heatmap(
                    z=cm,
                    x=["Predicted malignant", "Predicted benign"],
                    y=["Actual malignant", "Actual benign"],
                    text=cm, texttemplate="%{text}",
                    colorscale=[[0, "#172033"], [1, COLORS["accent"]]],
                    showscale=False,
                ))
                fig_cm.update_layout(xaxis=dict(side="bottom"), yaxis=dict(autorange="reversed"))
                st.plotly_chart(style_plot(fig_cm, "Teacher confusion matrix"), use_container_width=True)
                st.caption("Shows teacher prediction outcomes by actual and predicted class. Diagonal cells are correct classifications.")
        else:
            st.info("Teacher metrics file is unavailable.")

        st.subheader("Live traffic")
        if filtered_logs.empty:
            st.info("No live requests are available.")
        else:
            counts = live_counts(filtered_logs)
            l1, l2, l3, l4 = st.columns(4)
            l1.metric("Requests", len(filtered_logs))
            l2.metric("Allow", counts["allow"])
            l3.metric("Monitor", counts["monitor"])
            l4.metric("Block", counts["block"])

            if "timestamp" in filtered_logs.columns:
                traffic = filtered_logs.copy()
                traffic["_time"] = pd.to_datetime(numeric_series(traffic, "timestamp"), unit="s", errors="coerce")
                traffic["_time"] = traffic["_time"].fillna(pd.Timestamp.now())
                traffic["_bucket"] = traffic["_time"].dt.floor("10s")
                trend = traffic.groupby(["_bucket", "defence_action"]).size().reset_index(name="Requests")
            else:
                trend = filtered_logs.groupby("defence_action").size().reset_index(name="Requests")
                trend["_bucket"] = pd.Timestamp.now()
            fig_live = px.area(trend, x="_bucket", y="Requests", color="defence_action",
                               color_discrete_map=COLORS)
            st.plotly_chart(style_plot(fig_live, "Live request count"), use_container_width=True)
            st.caption("Tracks request volume over 10-second buckets. Changes indicate live traffic arriving and defence actions applied.")

            breakdown = pd.DataFrame({"Action": ["allow", "monitor", "block"],
                                      "Requests": [counts["allow"], counts["monitor"], counts["block"]]})
            fig_breakdown = px.bar(breakdown, x="Action", y="Requests", color="Action",
                                   color_discrete_map=COLORS)
            st.plotly_chart(style_plot(fig_breakdown, "Defence action breakdown"), use_container_width=True)
            st.caption("Compares current allow, monitor, and block totals. The dominant action summarizes the current request mix.")

    with tab2:
        if COMPARISON_PATH.exists():
            comparison = pd.read_csv(COMPARISON_PATH)
            summary = pd.read_csv(SUMMARY_PATH) if SUMMARY_PATH.exists() else pd.DataFrame()

            live_counts_tab2 = live_counts(filtered_logs)
            live_total = sum(live_counts_tab2.values())
            live_allow_ratio = live_counts_tab2["allow"] / live_total if live_total else 0.0
            live_monitor_ratio = live_counts_tab2["monitor"] / live_total if live_total else 0.0
            live_block_ratio = live_counts_tab2["block"] / live_total if live_total else 0.0

            st.subheader("Live defence")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Live requests", f"{live_total}")
            k2.metric("Allowed", f"{live_allow_ratio:.1%}", f"{live_counts_tab2['allow']} requests")
            k3.metric("Monitored", f"{live_monitor_ratio:.1%}", f"{live_counts_tab2['monitor']} requests")
            k4.metric("Blocked", f"{live_block_ratio:.1%}", f"{live_counts_tab2['block']} requests")

            st.subheader("Benchmark at query budget 140")
            if not summary.empty:
                budget_140 = summary[(summary.get("budget", pd.Series(dtype=float)) == 140)]
                if not budget_140.empty:
                    b140 = budget_140.iloc[0]
                    bk1, bk2, bk3, bk4 = st.columns(4)
                    bk1.metric("Fidelity", f"{float(b140.get('fidelity_mean', 0)):.3f}")
                    bk2.metric("Student accuracy", f"{float(b140.get('student_acc_mean', 0)):.3f}")
                    bk3.metric("Blocked", f"{float(b140.get('blocked_mean', 0)):.1f}")
                    bk4.metric("Benign blocked", f"{float(b140.get('benign_blocked_mean', 0)):.1f}")

            c1, c2 = st.columns(2)
            with c1:
                fig_fid = px.line(comparison, x="budget", y="teacher_student_fidelity", color="mode",
                                  markers=True)
                st.plotly_chart(style_plot(fig_fid, "Fidelity by query budget"), use_container_width=True)
                st.caption("Plots benchmark fidelity across query budgets for defence-off and defence-on modes.")
            with c2:
                fig_blk = px.bar(comparison, x="budget", y="blocked", color="mode", barmode="group")
                st.plotly_chart(style_plot(fig_blk, "Benchmark queries blocked"), use_container_width=True)
                st.caption("Compares benchmark blocked-query counts at each budget under both defence modes.")

            st.subheader("Live defence ratio")
            counts = live_counts(filtered_logs)
            total = sum(counts.values())
            simulated = 0
            if not summary.empty:
                on = summary[(summary.get("mode") == "defence_on") & (summary.get("budget") == 140)]
                if not on.empty:
                    simulated = int(float(on.iloc[0].get("blocked_mean", 0)))
            ratio_df = pd.DataFrame({
                "Outcome": ["Allowed", "Monitored", "Blocked", "Simulated baseline blocked"],
                "Requests": [counts["allow"], counts["monitor"], counts["block"], simulated],
            })
            fig_ratio = px.bar(ratio_df, x="Outcome", y="Requests",
                               color="Outcome",
                               color_discrete_map={"Allowed": COLORS["allow"], "Monitored": COLORS["monitor"],
                                                   "Blocked": COLORS["block"], "Simulated baseline blocked": COLORS["accent"]})
            st.plotly_chart(style_plot(fig_ratio, "Live and benchmark defence counts"), use_container_width=True)
            st.caption("Compares live allowed, monitored, and blocked requests with the simulated 140-budget blocked baseline.")
            if total:
                st.caption(f"Live block ratio: {counts['block'] / total:.1%}; live allow ratio: {counts['allow'] / total:.1%}.")
        else:
            st.info("Extraction benchmark data is unavailable.")

    with tab3:
        if filtered_logs.empty:
            st.info("No live session data is available.")
        else:
            if CLUSTERS_PATH.exists():
                stored_clusters = pd.read_csv(CLUSTERS_PATH)
                if not stored_clusters.empty:
                    stored_counts_col = pd.Series("low_risk", index=stored_clusters.index)
                    if "request_count" in stored_clusters and "max_rate" in stored_clusters:
                        stored_request_counts = pd.to_numeric(stored_clusters["request_count"], errors="coerce").fillna(0)
                        stored_rates = pd.to_numeric(stored_clusters["max_rate"], errors="coerce").fillna(0)
                        stored_counts_col.loc[(stored_request_counts >= 5) & (stored_request_counts < 10) & (stored_rates < 1)] = "medium_risk"
                        stored_counts_col.loc[(stored_request_counts >= 10) & (stored_rates < 1)] = "high_risk"
                        if "cluster_risk_label" in stored_clusters:
                            stored_counts_col.loc[stored_request_counts >= 10] = "high_risk"
                    stored_counts = stored_counts_col.value_counts()
                else:
                    stored_counts = pd.Series(dtype=int)
                st.subheader("Stored cluster benchmark")
                sc1, sc2, sc3 = st.columns(3)
                sc1.metric("Low risk", int(stored_counts.get("low_risk", 0)))
                sc2.metric("Medium risk", int(stored_counts.get("medium_risk", 0)))
                sc3.metric("High risk", int(stored_counts.get("high_risk", 0)))

            grouped = filtered_logs.groupby("session_id", dropna=False).agg(
                request_count=("request_count", "max") if "request_count" in filtered_logs.columns else ("session_id", "size"),
                max_rate=("request_rate_per_sec", "max") if "request_rate_per_sec" in filtered_logs.columns else ("session_id", "size"),
                max_repetition=("repeated_query_ratio", "max") if "repeated_query_ratio" in filtered_logs.columns else ("session_id", "size"),
            ).reset_index()
            if "request_count" not in filtered_logs.columns:
                grouped["request_count"] = grouped.groupby("session_id")["session_id"].transform("size")
            blocked = filtered_logs.assign(_blocked=filtered_logs["defence_action"].eq("block").astype(int)).groupby("session_id")["_blocked"].sum()
            grouped["blocked_count"] = grouped["session_id"].map(blocked).fillna(0)
            for col in ("request_count", "max_rate", "max_repetition", "blocked_count"):
                grouped[col] = pd.to_numeric(grouped[col], errors="coerce").fillna(0.0)

            session_actions = filtered_logs.groupby("session_id")["defence_action"].agg(
                lambda actions: "block" if "block" in set(actions) else ("monitor" if "monitor" in set(actions) else "allow")
            )
            action_risk = {"allow": "low_risk", "monitor": "medium_risk", "block": "high_risk"}
            grouped["cluster_risk_label"] = grouped["session_id"].map(session_actions).map(action_risk)

            if len(grouped) < 3:
                st.info("Clustering activates at 3 or more sessions; showing raw live session points.")
                fig_raw = px.scatter(grouped, x="request_count", y="max_rate", size="max_repetition",
                                     hover_data=["session_id", "max_repetition", "blocked_count"])
                st.plotly_chart(style_plot(fig_raw, "Live session points"), use_container_width=True)
                st.caption("Raw session points use request count and request rate; point size reflects repetition. K-Means activates with 3+ sessions.")
            else:
                features = ["request_count", "max_rate", "max_repetition", "blocked_count"]
                distinct_profiles = grouped[features].drop_duplicates()
                if len(distinct_profiles) < 3:
                    st.info("Clustering activates only when 3 or more distinct session profiles exist; showing raw live session points.")
                    fig_raw = px.scatter(grouped, x="request_count", y="max_rate", size="max_repetition",
                                         hover_data=["session_id", "max_repetition", "blocked_count"])
                    st.plotly_chart(style_plot(fig_raw, "Live session points"), use_container_width=True)
                    st.caption("Raw session points use request count and request rate; point size reflects repetition.")
                else:
                    scaler = StandardScaler()
                    scaled = scaler.fit_transform(grouped[features])
                    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
                    grouped["cluster"] = kmeans.fit_predict(scaled)
                    centers = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), columns=features)
                    centers["_risk"] = (
                        centers["request_count"].rank(method="average") * 0.25
                        + centers["max_rate"].rank(method="average") * 0.5
                        + centers["blocked_count"].rank(method="average") * 0.25
                    )
                    order = centers["_risk"].sort_values().index.tolist()
                    labels = {order[0]: "low_risk", order[1]: "medium_risk", order[2]: "high_risk"}
                    grouped["cluster_risk_label"] = grouped["cluster"].map(labels)
                    risk_colors = {"low_risk": "#1d4ed8", "medium_risk": COLORS["monitor"], "high_risk": COLORS["block"]}
                    fig_cluster = go.Figure()
                    for risk_label in ["low_risk", "medium_risk", "high_risk"]:
                        risk_rows = grouped[grouped["cluster_risk_label"] == risk_label]
                        if risk_rows.empty:
                            fig_cluster.add_trace(go.Scatter(
                                x=[None], y=[None], mode="markers",
                                marker=dict(color=risk_colors[risk_label], size=14),
                                name=f"{risk_label} (0)",
                                showlegend=True,
                            ))
                            continue
                        fig_cluster.add_trace(go.Scatter(
                            x=risk_rows["request_count"],
                            y=risk_rows["max_rate"],
                            mode="markers",
                            marker=dict(
                                color=risk_colors[risk_label],
                                size=10 + 14 * risk_rows["max_repetition"].clip(0, 1),
                                line=dict(color="#ffffff", width=1),
                            ),
                            name=f"{risk_label} ({len(risk_rows)})",
                            text=risk_rows["session_id"],
                            customdata=risk_rows[["blocked_count", "max_repetition"]].to_numpy(),
                            hovertemplate="Session=%{text}<br>Request count=%{x}<br>Max rate=%{y}<br>Blocked=%{customdata[0]}<br>Repetition=%{customdata[1]:.2f}<extra></extra>",
                        ))
                    st.plotly_chart(style_plot(fig_cluster, "Live K-Means session risk clusters"), use_container_width=True)
                    st.caption("Clusters sessions by volume, rate, repetition, and blocks. Labels are ordered by normalized risk centroids.")
                    st.dataframe(grouped, use_container_width=True, hide_index=True)

            st.subheader("Live cluster sessions")
            st.caption("Metrics below count session points in the live K-Means plot; stored benchmark counts are shown separately above.")
            live_risk_counts = grouped["cluster_risk_label"].value_counts()
            lc1, lc2, lc3 = st.columns(3)
            lc1.metric("Low risk", int(live_risk_counts.get("low_risk", 0)))
            lc2.metric("Medium risk", int(live_risk_counts.get("medium_risk", 0)))
            lc3.metric("High risk", int(live_risk_counts.get("high_risk", 0)))

    with tab4:
        if filtered_logs.empty:
            st.info("No API logs found yet.")
        else:
            filtered = filtered_logs.copy()
            counts = live_counts(filtered)
            risk_counts = filtered["risk_category"].value_counts() if "risk_category" in filtered.columns else pd.Series(dtype=int)
            total_logs = int(live_logs.attrs.get("total_logs", len(filtered)))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Logged requests", f"{total_logs}", f"{len(filtered)} loaded rows")
            c2.metric("Low / Allow", f"{risk_counts.get('low', 0)}", f"{counts['allow']} allow")
            c3.metric("Medium / Monitor", f"{risk_counts.get('medium', 0)}", f"{counts['monitor']} monitor")
            c4.metric("High / Block", f"{risk_counts.get('high', 0)}", f"{counts['block']} block")

            display_logs = filtered.drop(columns=["_live_row_key"], errors="ignore")
            st.dataframe(display_logs.tail(100).iloc[::-1], use_container_width=True, hide_index=True)
            st.caption("Metrics use every loaded matching log row (up to the 500-row API window); Logged requests is the API lifetime total.")

            sessions = sorted(filtered["session_id"].unique().tolist())
            session_index = {session: i for i, session in enumerate(sessions)}
            action_index = {"allow": 0, "monitor": 1, "block": 2}
            fig3d = go.Figure()
            for action in ("allow", "monitor", "block"):
                action_rows = filtered[filtered["defence_action"] == action]
                totals = action_rows.groupby("session_id").size().reindex(sessions, fill_value=0)
                xs, ys, zs = [], [], []
                for session, count in totals.items():
                    x = session_index[session]
                    y = action_index[action]
                    xs += [x, x, None]
                    ys += [y, y, None]
                    zs += [0, float(count), None]
                fig3d.add_trace(go.Scatter3d(
                    x=xs, y=ys, z=zs, mode="lines+markers",
                    line=dict(color=COLORS[action], width=8),
                    marker=dict(color=COLORS[action], size=4),
                    name=action,
                ))
            fig3d.update_layout(
                title=dict(text="Live request counts by action and session", x=0.01, xanchor="left",
                           font=dict(size=15, color="#ffffff")),
                paper_bgcolor="#111111",
                plot_bgcolor="#111111",
                font=dict(family="IBM Plex Mono, monospace", color="#bdbdbd", size=11),
                scene=dict(
                    xaxis=dict(title="Session", tickmode="array", tickvals=list(range(len(sessions))),
                               ticktext=[str(s)[:24] for s in sessions]),
                    yaxis=dict(title="Action", tickmode="array", tickvals=[0, 1, 2], ticktext=["allow", "monitor", "block"]),
                    zaxis=dict(title="Request count"),
                    bgcolor="#111111",
                ),
                legend=dict(orientation="h", yanchor="bottom", y=0.98, xanchor="right", x=1,
                            font=dict(size=10)),
                margin=dict(l=0, r=0, t=55, b=0),
            )
            st.plotly_chart(fig3d, use_container_width=True)
            st.caption("3D bars show request counts for each session and defence action; height is count. Drag to rotate and scroll to zoom.")


render_dashboard()
