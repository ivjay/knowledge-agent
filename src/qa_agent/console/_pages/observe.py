"""Observe page: shows Langfuse traces for agent runs.

Displays each step, tool call, retrieved passage, token count and duration
as the run happens.  Includes charts for token usage, latency distribution,
and step-type breakdown.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd
import plotly.express as px
import streamlit as st

from qa_agent.config import get_settings


def _langfuse_client():
    """Return a Langfuse client if configured, else None."""
    settings = get_settings()
    if not settings.langfuse.is_configured:
        return None
    from langfuse import Langfuse

    return Langfuse(
        public_key=settings.langfuse.public_key,
        secret_key=settings.langfuse.secret_key,
        host=settings.langfuse.host,
    )


def _format_duration(start, end) -> str:
    if start and end:
        delta = end - start
        ms = delta.total_seconds() * 1000
        if ms < 1000:
            return f"{ms:.0f}ms"
        return f"{ms / 1000:.1f}s"
    return "—"


def _duration_ms(start, end) -> float | None:
    if start and end:
        return (end - start).total_seconds() * 1000
    return None


def render() -> None:
    st.title("Observe")
    st.caption("Live view of agent runs from Langfuse traces.")

    settings = get_settings()
    if not settings.langfuse.is_configured:
        st.warning(
            "Langfuse is not configured. Set `LANGFUSE_PUBLIC_KEY`, "
            "`LANGFUSE_SECRET_KEY`, and `LANGFUSE_HOST` in your `.env` file."
        )
        st.markdown(
            f"**Host:** `{settings.langfuse.host}`  \n"
            f"**Public key set:** {'Yes' if settings.langfuse.public_key else 'No'}  \n"
            f"**Secret key set:** {'Yes' if settings.langfuse.secret_key else 'No'}"
        )
        return

    client = _langfuse_client()
    if client is None:
        st.error("Could not create Langfuse client.")
        return

    st.success(f"Connected to Langfuse at `{settings.langfuse.host}`")

    # Fetch recent observations grouped by trace
    st.subheader("Recent traces")
    try:
        result = client.api.observations.get_many(limit=50)
        if not result.data:
            st.info("No traces found yet. Run a pipeline to generate one.")
            return

        observations = result.data

        # ----- Overview metrics -------------------------------------------------
        total_tokens = sum(obs.total_tokens or 0 for obs in observations)
        generations = [obs for obs in observations if obs.type == "GENERATION"]
        spans = [obs for obs in observations if obs.type == "SPAN"]

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Total observations", len(observations))
        with m2:
            st.metric("Generations", len(generations))
        with m3:
            st.metric("Spans", len(spans))
        with m4:
            st.metric("Total tokens", f"{total_tokens:,}")

        st.divider()

        # ----- Charts -----------------------------------------------------------
        # Build a DataFrame for analysis
        obs_rows = []
        for obs in observations:
            dur = _duration_ms(obs.start_time, obs.end_time)
            obs_rows.append(
                {
                    "name": obs.name or "unknown",
                    "type": obs.type or "unknown",
                    "tokens": obs.total_tokens or 0,
                    "model": obs.model or "—",
                    "duration_ms": dur,
                    "trace_id": obs.trace_id,
                }
            )
        obs_df = pd.DataFrame(obs_rows)

        chart_left, chart_right = st.columns(2)

        with chart_left:
            # Token usage by step name
            token_df = (
                obs_df.groupby("name")["tokens"]
                .sum()
                .reset_index()
                .sort_values("tokens", ascending=True)
            )
            token_df = token_df[token_df["tokens"] > 0]
            if not token_df.empty:
                fig_tokens = px.bar(
                    token_df,
                    x="tokens",
                    y="name",
                    orientation="h",
                    title="Token Usage by Step",
                    labels={"name": "Step", "tokens": "Tokens"},
                    color="tokens",
                    color_continuous_scale="Blues",
                )
                fig_tokens.update_layout(
                    coloraxis_showscale=False,
                    margin=dict(t=40, b=40, l=80, r=20),
                )
                st.plotly_chart(fig_tokens, use_container_width=True)
            else:
                st.info("No token data available.")

        with chart_right:
            # Latency distribution by step name
            dur_df = obs_df.dropna(subset=["duration_ms"])
            if not dur_df.empty:
                fig_dur = px.box(
                    dur_df,
                    x="name",
                    y="duration_ms",
                    title="Latency Distribution by Step",
                    labels={"name": "Step", "duration_ms": "Duration (ms)"},
                    color="type",
                    color_discrete_map={
                        "GENERATION": "#3498db",
                        "SPAN": "#2ecc71",
                    },
                )
                fig_dur.update_layout(
                    margin=dict(t=40, b=40, l=40, r=20),
                )
                st.plotly_chart(fig_dur, use_container_width=True)
            else:
                st.info("No duration data available.")

        # Observation type breakdown
        type_counts = obs_df["type"].value_counts().reset_index()
        type_counts.columns = ["type", "count"]
        fig_types = px.pie(
            type_counts,
            names="type",
            values="count",
            title="Observation Type Breakdown",
            color="type",
            color_discrete_map={
                "GENERATION": "#3498db",
                "SPAN": "#2ecc71",
                "EVENT": "#f39c12",
            },
            hole=0.4,
        )
        fig_types.update_traces(textinfo="label+percent+value")
        fig_types.update_layout(margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_types, use_container_width=True)

        st.divider()

        # ----- Trace list -------------------------------------------------------
        st.subheader("Trace Details")

        # Group observations by trace_id
        traces: dict[str, list] = {}
        for obs in observations:
            tid = obs.trace_id
            if tid not in traces:
                traces[tid] = []
            traces[tid].append(obs)

        for trace_id, trace_obs in traces.items():
            first = trace_obs[0]
            trace_tokens = sum(o.total_tokens or 0 for o in trace_obs)
            with st.expander(
                f"Trace {trace_id[:12]}... "
                f"| {len(trace_obs)} step(s) "
                f"| {trace_tokens:,} tokens "
                f"| {first.start_time}"
            ):
                for obs in trace_obs:
                    st.markdown(f"**{obs.name or 'step'}** ({obs.type})")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total tokens", obs.total_tokens or 0)
                    with col2:
                        st.metric("Model", obs.model or "—")
                    with col3:
                        st.metric(
                            "Duration",
                            _format_duration(obs.start_time, obs.end_time),
                        )

                    if obs.input:
                        st.markdown("**Input:**")
                        st.json(obs.input)
                    if obs.output:
                        st.markdown("**Output:**")
                        st.json(obs.output)
                    if obs.metadata:
                        st.markdown("**Metadata:**")
                        st.json(obs.metadata)
                    st.divider()

    except Exception as e:
        st.error(f"Error fetching traces: {e}")
        st.info(
            "Make sure your Langfuse instance is reachable "
            f"at `{settings.langfuse.host}`."
        )
