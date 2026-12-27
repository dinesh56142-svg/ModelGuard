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
    .stApp { background: #0b0f14; color: #e6edf3; }
    .block-container { max-width: 1460px; padding-top: 1.35rem; }
    [data-testid="stHeader"] { background: #0b0f14; }
    [data-testid="stSidebar"] { background: #11161d; border-right: 1px solid #242c37; }
    [data-testid="stSidebar"] .block-container { padding-top: 1.35rem; }
    h1, h2, h3, p, span, label, div { font-family: Inter, system-ui, sans-serif; }
    h1 { color: #f3f6f8 !important; font-size: 1.7rem !important; font-weight: 650 !important; letter-spacing: -.035em; margin-bottom: 1.2rem !important; }
    h2, h3 { color: #d7dee6 !important; font-weight: 600 !important; }
    [data-testid="stMetric"] {
        background: #131820;
        border: 1px solid #242c37;
        border-radius: 10px;
        padding: .9rem 1rem;
        box-shadow: none;
    }
    [data-testid="stMetricLabel"] { color: #8b98a8 !important; }
    [data-testid="stMetricValue"] { color: #f3f6f8 !important; }
    [data-baseweb="tab-list"] { border-bottom: 1px solid #242c37; gap: .35rem; }
    [data-baseweb="tab"] { height: 2.55rem; color: #8b98a8; }
    [data-baseweb="tab"][aria-selected="true"] { color: #f3f6f8; border-bottom: 2px solid #4c8dff; }
    .stCaption { color: #8b98a8 !important; }
    [data-testid="stDataFrame"] { border: 1px solid #242c37; border-radius: 8px; overflow: hidden; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #11161d;
        border: 1px solid #242c37 !important;
        border-radius: 8px;
        padding: .35rem .65rem .15rem;
    }
    div.stButton > button {
        border: 1px solid #303946;
        background: #181e27;
        color: #d7dee6;
        border-radius: 7px;
    }
    div.stButton > button:hover { border-color: #4c8dff; color: #ffffff; }
    hr { border-color: #242c37; }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_plot(fig, title=None):
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=15, color="#f3f6f8")),
        paper_bgcolor="#131820",
        plot_bgcolor="#131820",
        font=dict(family="Inter, system-ui, sans-serif", color="#b8c2cf", size=11),
        margin=dict(l=54, r=22, t=55, b=42),
        autosize=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1,
            bgcolor="rgba(19,24,32,0)",
            font=dict(size=10),
            itemsizing="constant",
        ),
        hoverlabel=dict(bgcolor="#1b222d", bordercolor="#303946", font_color="#f3f6f8"),
    )
    fig.update_xaxes(
        gridcolor="#242c37",
        griddash="dot",
        zeroline=False,
        linecolor="#303946",
        tickfont=dict(size=10, color="#8b98a8"),
        title_font=dict(size=11, color="#b8c2cf"),
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor="#242c37",
        griddash="dot",
        zeroline=False,
        linecolor="#303946",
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
    if "defence_action" not in df.columns:
        df["defence_action"] = "allow"
    df["defence_action"] = df["defence_action"].astype(str).str.lower()
    df.loc[~df["defence_action"].isin(["allow", "monitor", "block"]), "defence_action"] = "allow"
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
        controls = st.columns([1.15, 1.6, 1.15, .7])
        action_options = ["allow", "monitor", "block"]
        session_options = sorted(live_logs["session_id"].unique().tolist()) if not live_logs.empty else []
        source_options = sorted(live_logs["source_type"].unique().tolist()) if not live_logs.empty and "source_type" in live_logs else []
        with controls[0]:
            action_filter = st.multiselect(
                "Defence action", action_options, default=[], key="live_action_filter",
                placeholder="All actions",
            )
        with controls[1]:
            session_filter = st.multiselect(
                "Session", session_options, default=[], key="live_session_filter",
                placeholder="All sessions",
            )
        with controls[2]:
            source_filter = st.multiselect(
                "Source", source_options, default=[], key="live_source_filter",
                placeholder="All sources",
            )
        with controls[3]:
            st.write("")
            if st.button("Reset", use_container_width=True, help="Clear all live filters"):
                for key in ("live_action_filter", "live_session_filter", "live_source_filter"):
                    st.session_state.pop(key, None)
                st.rerun()

    filtered_logs = live_logs.copy()
    if action_filter:
        filtered_logs = filtered_logs[filtered_logs["defence_action"].isin(action_filter)]
    if session_filter:
        filtered_logs = filtered_logs[filtered_logs["session_id"].isin(session_filter)]
    if source_filter:
        filtered_logs = filtered_logs[filtered_logs["source_type"].isin(source_filter)]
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
            if not summary.empty:
                budget_140 = summary[(summary.get("budget", pd.Series(dtype=float)) == 140)]
                if not budget_140.empty:
                    b140 = budget_140.iloc[0]
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Fidelity", f"{float(b140.get('fidelity_mean', 0)):.3f}")
                    k2.metric("Student accuracy", f"{float(b140.get('student_acc_mean', 0)):.3f}")
                    k3.metric("Blocked", f"{float(b140.get('blocked_mean', 0)):.1f}")
                    k4.metric("Benign blocked", f"{float(b140.get('benign_blocked_mean', 0)):.1f}")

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

            if len(grouped) < 3:
                st.info("Clustering activates at 3 or more sessions; showing raw live session points.")
                fig_raw = px.scatter(grouped, x="request_count", y="max_rate", size="max_repetition",
                                     hover_data=["session_id", "max_repetition", "blocked_count"])
                st.plotly_chart(style_plot(fig_raw, "Live session points"), use_container_width=True)
                st.caption("Raw session points use request count and request rate; point size reflects repetition. K-Means activates with 3+ sessions.")
            else:
                features = ["request_count", "max_rate", "max_repetition", "blocked_count"]
                scaled = StandardScaler().fit_transform(grouped[features])
                kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
                grouped["cluster"] = kmeans.fit_predict(scaled)
                centers = pd.DataFrame(StandardScaler().fit(grouped[features]).inverse_transform(kmeans.cluster_centers_), columns=features)
                centers["_risk"] = centers["request_count"].rank(method="average") * 0.25 + centers["max_rate"].rank(method="average") * 0.5 + centers["blocked_count"].rank(method="average") * 0.25
                order = centers["_risk"].sort_values().index.tolist()
                labels = {order[0]: "low_risk", order[1]: "medium_risk", order[2]: "high_risk"}
                grouped["cluster_risk_label"] = grouped["cluster"].map(labels)
                fig_cluster = px.scatter(grouped, x="request_count", y="max_rate", color="cluster_risk_label",
                                         size="max_repetition", hover_data=["session_id", "blocked_count", "max_repetition"],
                                         color_discrete_map={"low_risk": COLORS["allow"], "medium_risk": COLORS["monitor"], "high_risk": COLORS["block"]})
                st.plotly_chart(style_plot(fig_cluster, "Live K-Means session risk clusters"), use_container_width=True)
                st.caption("Clusters sessions by volume, rate, repetition, and blocks. Labels are ordered by normalized rate and risk centroids.")
                st.dataframe(grouped, use_container_width=True, hide_index=True)

    with tab4:
        if filtered_logs.empty:
            st.info("No API logs found yet.")
        else:
            filtered = filtered_logs
            counts = live_counts(filtered)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Logged requests", len(filtered))
            c2.metric("Allow", counts["allow"])
            c3.metric("Monitor", counts["monitor"])
            c4.metric("Block", counts["block"])

            st.dataframe(filtered.tail(100).iloc[::-1], use_container_width=True, hide_index=True)
            st.caption("The table shows the newest matching live log rows first. Empty filters include all defence actions.")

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
                           font=dict(size=15, color="#f3f6f8")),
                paper_bgcolor="#131820",
                plot_bgcolor="#131820",
                font=dict(family="Inter, system-ui, sans-serif", color="#b8c2cf", size=11),
                scene=dict(
                    xaxis=dict(title="Session", tickmode="array", tickvals=list(range(len(sessions))),
                               ticktext=[str(s)[:24] for s in sessions]),
                    yaxis=dict(title="Action", tickmode="array", tickvals=[0, 1, 2], ticktext=["allow", "monitor", "block"]),
                    zaxis=dict(title="Request count"),
                    bgcolor="#131820",
                ),
                legend=dict(orientation="h", yanchor="bottom", y=0.98, xanchor="right", x=1,
                            font=dict(size=10)),
                margin=dict(l=0, r=0, t=55, b=0),
            )
            st.plotly_chart(fig3d, use_container_width=True)
            st.caption("3D bars show request counts for each session and defence action; height is count. Drag to rotate and scroll to zoom.")


render_dashboard()
