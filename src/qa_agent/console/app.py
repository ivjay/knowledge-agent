"""Workbench entry point. Run with: streamlit run src/qa_agent/console/app.py"""

import streamlit as st

st.set_page_config(page_title="QA Agent Workbench", layout="wide")

st.sidebar.title("QA Agent")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Module",
    ["Demo", "Learn", "Guide", "Observe", "Transform", "RAG", "Prompt",
     "Evaluations", "Datasets", "Analyze", "Review", "Monitor", "Library", "Test"],
)

st.sidebar.markdown("---")
st.sidebar.caption("QA Agent Workbench")

if page == "Demo":
    from qa_agent.console._pages.demo import render
    render()
elif page == "Learn":
    from qa_agent.console._pages.learn import render
    render()
elif page == "Guide":
    from qa_agent.console._pages.guide import render
    render()
elif page == "Observe":
    from qa_agent.console._pages.observe import render
    render()
elif page == "Transform":
    from qa_agent.console._pages.transform import render
    render()
elif page == "RAG":
    from qa_agent.console._pages.rag import render
    render()
elif page == "Prompt":
    from qa_agent.console._pages.prompt import render
    render()
elif page == "Evaluations":
    from qa_agent.console._pages.evaluations import render
    render()
elif page == "Datasets":
    from qa_agent.console._pages.datasets import render
    render()
elif page == "Analyze":
    from qa_agent.console._pages.analyze import render
    render()
elif page == "Review":
    from qa_agent.console._pages.review import render
    render()
elif page == "Monitor":
    from qa_agent.console._pages.monitor import render
    render()
elif page == "Library":
    from qa_agent.console._pages.library import render
    render()
elif page == "Test":
    from qa_agent.console._pages.test_page import render
    render()
