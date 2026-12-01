import streamlit as st
from intent_parser import parse_intent
from graph_queries import query_destinations
from hybrid_retriever import keyword_search, vector_search
from web_fallback import web_search
from langchain_groq import ChatGroq

# ------------------ LLM ------------------
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# ------------------ GraphRAG Logic ------------------
def answer_question(question: str):
    intent = parse_intent(question)

    graph_results = query_destinations(
        season=intent["season"],
        budget=intent["budget"],
        country=intent["country"]
    )

    # ---------- GRAPH ANSWER ----------
    if graph_results:
        prompt = f"""
        You are a GraphRAG assistant.

        Answer ONLY using these graph facts.
        Mention node names and relationships as proof.

        Graph Facts:
        {graph_results}

        Question:
        {question}
        """

        response = llm.invoke(prompt)

        return {
            "answer": response.content,
            "source": "Neo4j Knowledge Graph",
            "proof": graph_results
        }

    # ---------- FALLBACK ----------
    web_results = web_search(question)

    prompt = f"""
    Knowledge graph does NOT contain this information.

    Answer using the following web sources and cite them.

    Sources:
    {web_results}

    Question:
    {question}
    """

    response = llm.invoke(prompt)

    return {
        "answer": response.content,
        "source": "Internet",
        "proof": web_results
    }

# ------------------ Streamlit UI ------------------
st.set_page_config(
    page_title="Travel GraphRAG QA",
    layout="wide"
)

st.title("🌍 Travel GraphRAG QA Chatbot")
st.caption("Graph-first RAG over Neo4j with Groq LLM")

question = st.text_input("Ask a travel question:")

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Querying knowledge graph..."):
            result = answer_question(question)

        st.subheader("✅ Answer")
        st.write(result["answer"])

        st.subheader("🔍 Source")
        st.info(result["source"])

        with st.expander("📌 Proof / Evidence"):
            st.json(result["proof"])
