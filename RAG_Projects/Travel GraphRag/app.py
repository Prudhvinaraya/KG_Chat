import os
import streamlit as st
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_neo4j import Neo4jGraph

from wiki_scraper import extract_text_from_wikipedia
from kg_builder import build_kg_from_text, ensure_constraints
from rag_engine import answer_question

# ----------------- Config -----------------
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USERNAME = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

st.set_page_config(page_title="Travel GraphRAG", layout="wide")

st.title("🌍 Travel GraphRAG (Neo4j + Groq + Tavily + NVIDIA Embeddings)")

# ----------------- LLMs -----------------
qa_llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model="llama-3.1-8b-instant",  # change if needed
    temperature=0.2,
)

judge_llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model="llama-3.1-8b-instant",  # cheaper judge
    temperature=0.0,
)

# ----------------- Neo4j connection -----------------
graph = Neo4jGraph(url=NEO4J_URI, username=NEO4J_USERNAME, password=NEO4J_PASSWORD)
ensure_constraints(graph)

# ----------------- Session state -----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ----------------- Sidebar: Ingest Wikipedia -----------------
with st.sidebar:
    st.header("📥 Ingest Wikipedia URL")
    wiki_url = st.text_input("Wikipedia URL", placeholder="https://en.wikipedia.org/wiki/Tirupati")

    if st.button("Build / Update Knowledge Graph"):
        if not wiki_url.strip():
            st.error("Please paste a Wikipedia URL.")
        else:
            with st.spinner("Extracting & cleaning Wikipedia text..."):
                text = extract_text_from_wikipedia(wiki_url)

            if not text or len(text) < 500:
                st.error("Could not extract enough text from this URL.")
            else:
                with st.spinner("Building graph with LLMGraphTransformer and storing into Neo4j..."):
                    # Keep ontology small for better consistency
                    allowed_nodes = ["Destination", "Attraction", "Cuisine", "Activity", "Season", "Transport"]
                    allowed_relationships = [
                        "HAS_ATTRACTION", "FAMOUS_FOR_FOOD", "POPULAR_ACTIVITY",
                        "BEST_VISIT_IN", "REACHABLE_BY", "LOCATED_IN"
                    ]
                    n_chunks = build_kg_from_text(
                    graph=graph,
                    llm_for_graph=qa_llm,
                    text=text,
                    wiki_url=wiki_url,   # ✅ add this
                    allowed_nodes=allowed_nodes,
                    allowed_relationships=allowed_relationships,
                    )
                st.success(f"✅ Done. Processed {n_chunks} chunks and updated Neo4j.")

    st.divider()
    st.caption("Querying uses: Vector first → Judge → Web fallback with citations → Stores evidence back to Neo4j.")

# ----------------- Chat UI (top, ChatGPT style) -----------------
chat_container = st.container()

with chat_container:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

prompt = st.chat_input("Ask your Travel Graph...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking... (KG → Judge → Web if needed)"):
            result = answer_question(
                graph=graph,
                neo4j_url=NEO4J_URI,
                neo4j_username=NEO4J_USERNAME,
                neo4j_password=NEO4J_PASSWORD,
                tavily_api_key=TAVILY_API_KEY,
                groq_llm_for_qa=qa_llm,
                groq_llm_for_judge=judge_llm,
                question=prompt,
            )

        st.markdown(result["answer"])
        st.caption(f"Source: {result['source']}")

    st.session_state.messages.append({"role": "assistant", "content": result["answer"]})
