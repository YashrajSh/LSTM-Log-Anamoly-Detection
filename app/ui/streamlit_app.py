from pathlib import Path
import ast

import pandas as pd
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/analyze"
HDFS_API_URL = "http://127.0.0.1:8000/analyze-hdfs-template"
DEFAULT_HDFS_TRACE_PATH = Path(
    r"C:\Users\HP\.cache\kagglehub\datasets\ayenuryrr\loghub-hdfs-hadoop-distributed-file-system-data\versions\3\HDFS_v1\preprocessed\Event_traces.csv"
)

st.set_page_config(page_title="Log Anomaly Dashboard", layout="wide")
st.title("LSTM Log Anomaly Detection")
st.caption("Sequence-aware anomaly detection with optional agentic reasoning.")

mode = st.radio("Analysis Mode", ["Generic log file", "HDFS template traces"], horizontal=True)
enable_agent = st.toggle("Enable agentic reasoning", value=True)
top_refs = st.slider("Knowledge snippets to retrieve", 1, 8, 4)

if mode == "Generic log file":
    uploaded_file = st.file_uploader("Upload a log file", type=["log", "txt"])
    if uploaded_file:
        lines = uploaded_file.read().decode("utf-8", errors="ignore").splitlines()
        lines = [line for line in lines if line.strip()]

        st.subheader("Input Preview")
        st.code("\n".join(lines[:20]) or "No lines found.")

        if st.button("Analyze"):
            with st.spinner("Calling backend..."):
                response = requests.post(
                    API_URL,
                    json={
                        "logs": lines,
                        "enable_agent": enable_agent,
                        "top_references": top_refs,
                    },
                    timeout=120,
                )

            if response.ok:
                payload = response.json()
                st.metric("Status", payload["status"])
                st.metric("Score", f'{payload["score"]:.4f}')
                st.metric("Threshold", f'{payload["threshold"]:.4f}')

                window_df = pd.DataFrame(payload["window_results"])
                if not window_df.empty:
                    st.subheader("Window Scores")
                    st.line_chart(window_df.set_index("window_index")["cross_entropy"])
                    st.dataframe(window_df, use_container_width=True)

                if payload.get("reasoning"):
                    st.subheader("Agentic Diagnosis")
                    reasoning = payload["reasoning"]
                    st.markdown(f"**Root Cause**: {reasoning['root_cause']}")
                    st.markdown(f"**Recommended Action**: {reasoning['recommended_action']}")
                    st.markdown("**Summary**")
                    st.write(reasoning["summary"])

                    refs = reasoning.get("references", [])
                    if refs:
                        st.markdown("**References**")
                        for ref in refs:
                            st.write(f"- {ref}")
            else:
                st.error(response.text)
    else:
        example_path = Path("data/raw/test_mixed.log")
        st.info(
            "Upload a `.log` or `.txt` file. "
            f"If you want a quick local test, place a sample file at `{example_path}` first."
        )
else:
    uploaded_csv = st.file_uploader("Upload HDFS Event_traces.csv", type=["csv"])
    if uploaded_csv is not None:
        df = pd.read_csv(uploaded_csv)
        st.caption("Using uploaded HDFS trace file.")
    elif DEFAULT_HDFS_TRACE_PATH.exists():
        df = pd.read_csv(DEFAULT_HDFS_TRACE_PATH)
        st.caption(f"Auto-loaded HDFS traces from `{DEFAULT_HDFS_TRACE_PATH}`.")
    else:
        df = None

    if df is not None:
        st.write(f"Loaded {len(df)} traces")
        block_options = df["BlockId"].tolist()[:1000]
        selected_block = st.selectbox("Select BlockId", block_options)
        selected_row = df[df["BlockId"] == selected_block].iloc[0]
        events = [item.strip() for item in ast.literal_eval(selected_row["Features"].replace("[", "['").replace("]", "']").replace(",", "','").replace("''", "'"))]
        st.markdown(f"**Label in file**: {selected_row['Label']}")
        st.markdown(f"**Trace length**: {len(events)} events")
        st.code("\n".join(events[:30]))

        if st.button("Analyze HDFS Trace"):
            with st.spinner("Calling HDFS template model..."):
                response = requests.post(
                    HDFS_API_URL,
                    json={
                        "block_id": selected_block,
                        "events": events,
                        "enable_agent": enable_agent,
                        "top_references": top_refs,
                    },
                    timeout=180,
                )
            if response.ok:
                payload = response.json()
                st.metric("Status", payload["status"])
                st.metric("Score", f'{payload["score"]:.4f}')
                st.metric("Threshold", f'{payload["threshold"]:.4f}')
                window_df = pd.DataFrame(payload["window_results"])
                if not window_df.empty:
                    st.subheader("Trace Window Scores")
                    st.line_chart(window_df.set_index("window_index")["cross_entropy"])
                    st.dataframe(window_df, use_container_width=True)
                if payload.get("reasoning"):
                    reasoning = payload["reasoning"]
                    st.subheader("Agentic Diagnosis")
                    st.markdown(f"**Root Cause**: {reasoning['root_cause']}")
                    st.markdown(f"**Recommended Action**: {reasoning['recommended_action']}")
                    st.write(reasoning["summary"])
                    refs = reasoning.get("references", [])
                    if refs:
                        st.markdown("**References**")
                        for ref in refs:
                            st.write(f"- {ref}")
            else:
                st.error(response.text)
    else:
        st.info("Upload the HDFS `Event_traces.csv` file to test the 80%+ template model.")
