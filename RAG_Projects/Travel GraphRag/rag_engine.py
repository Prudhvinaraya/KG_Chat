# rag_engine.py
import os
import json
import re
import uuid
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv
load_dotenv()

from tavily import TavilyClient

from langchain_community.vectorstores import Neo4jVector
from langchain_neo4j import Neo4jGraph

from langchain.chains import RetrievalQA, GraphCypherQAChain
from langchain.prompts import PromptTemplate

from utils import is_structured_question, now_iso

from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings


# ---------------- Embeddings ----------------
def make_embeddings() -> NVIDIAEmbeddings:
    nvidia_key = os.getenv("NVIDIA_API_KEY", "")
    if not nvidia_key:
        raise ValueError("NVIDIA_API_KEY is missing. Please set it in env or .env file.")
    return NVIDIAEmbeddings(
        model="nvidia/llama-3.2-nemoretriever-300m-embed-v2",
        api_key=nvidia_key,
        truncate="NONE",
    )


# ---------------- Prompts ----------------
JUDGE_PROMPT = PromptTemplate(
    input_variables=["question", "context"],
    template=(
        "You are a strict judge.\n"
        "Question: {question}\n\n"
        "Context:\n{context}\n\n"
        "Decide if the context is sufficient to answer precisely.\n"
        "Return ONLY JSON. No extra text. Use lowercase true/false.\n"
        'Format exactly: {"answerable": true/false, "reason": "...", "missing": "..."}'
    ),
)

WEB_ANSWER_PROMPT = PromptTemplate(
    input_variables=["question", "web_context"],
    template=(
        "Answer the question using ONLY the web_context.\n"
        "If the web_context is insufficient, say what is missing.\n\n"
        "Question: {question}\n\n"
        "web_context:\n{web_context}\n\n"
        "Write a helpful answer and keep it factual."
    ),
)


# ---------------- Judge (robust JSON parsing) ----------------
def _safe_json_extract(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        text = m.group(0)
    return json.loads(text)


def run_answerability_judge(judge_llm, question: str, context: str) -> Dict[str, Any]:
    try:
        msg = (JUDGE_PROMPT | judge_llm).invoke({"question": question, "context": context})
        content = getattr(msg, "content", str(msg))
        return _safe_json_extract(content)
    except Exception:
        return {"answerable": False, "reason": "Judge failed / invalid JSON", "missing": "Unknown"}


# ---------------- Ensure WikiChunk embeddings exist ----------------
def ensure_wikichunk_embeddings(graph: Neo4jGraph, embeddings: NVIDIAEmbeddings, batch_size: int = 200) -> int:
    """
    Create embeddings for WikiChunk nodes missing embeddings.
    Returns how many chunks were embedded in this call.
    """
    rows = graph.query(
        """
        MATCH (c:WikiChunk)
        WHERE c.embedding IS NULL AND c.content IS NOT NULL
        RETURN c.id AS id, c.content AS content
        LIMIT $limit
        """,
        params={"limit": batch_size},
    )

    count = 0
    for r in rows or []:
        cid = r.get("id")
        text = r.get("content", "")
        if not cid or not text:
            continue
        vec = embeddings.embed_query(text)
        graph.query(
            """
            MATCH (c:WikiChunk {id:$id})
            SET c.embedding = $embedding
            """,
            params={"id": cid, "embedding": vec},
        )
        count += 1
    return count


# ---------------- Vector Indexes ----------------
def make_wikichunk_vector_index(neo4j_url, neo4j_username, neo4j_password, embeddings: NVIDIAEmbeddings) -> Neo4jVector:
    return Neo4jVector.from_existing_graph(
        embedding=embeddings,
        url=neo4j_url,
        username=neo4j_username,
        password=neo4j_password,
        index_name="wiki_chunks",
        node_label="WikiChunk",
        text_node_properties=["content"],
        embedding_node_property="embedding",
    )


def make_web_vector_index(neo4j_url: str, neo4j_username: str, neo4j_password: str, embeddings: NVIDIAEmbeddings) -> Neo4jVector:
    return Neo4jVector.from_existing_graph(
        embedding=embeddings,
        url=neo4j_url,
        username=neo4j_username,
        password=neo4j_password,
        index_name="web_evidence",
        node_label="WebChunk",
        text_node_properties=["title", "content", "url"],
        embedding_node_property="embedding",
    )


# ---------------- Web evidence storage ----------------
def store_web_evidence(graph: Neo4jGraph, sources: List[Dict[str, Any]]) -> None:
    for s in sources:
        url = s.get("url", "")
        title = s.get("title", "") or "Untitled"
        content = s.get("content", "") or s.get("snippet", "") or ""

        if not url or not content:
            continue

        chunk_id = str(uuid.uuid4())
        graph.query(
            """
            MERGE (src:WebSource {url:$url})
            ON CREATE SET src.title=$title, src.created_at=$now
            ON MATCH  SET src.last_seen_at=$now, src.title=coalesce(src.title,$title)

            CREATE (c:WebChunk {id:$id})
            SET c.title=$title, c.content=$content, c.url=$url, c.fetched_at=$now

            MERGE (c)-[:FROM_SOURCE]->(src)
            """,
            params={"url": url, "title": title, "content": content, "id": chunk_id, "now": now_iso()},
        )


def format_citations(sources: List[Dict[str, Any]]) -> str:
    lines = []
    for i, s in enumerate(sources, start=1):
        title = s.get("title", "Source")
        url = s.get("url", "")
        if url:
            lines.append(f"[{i}] {title} — {url}")
    return "\n".join(lines)


# ---------------- Web fallback ----------------
def web_fallback_answer(
    tavily_api_key: str,
    qa_llm,
    question: str,
    max_results: int = 5,
) -> Tuple[str, List[Dict[str, Any]]]:
    tv = TavilyClient(api_key=tavily_api_key)
    res = tv.search(
        query=question,
        max_results=max_results,
        include_answer=False,
        include_raw_content=False,
    )

    sources = res.get("results", []) if isinstance(res, dict) else []

    web_context_parts = []
    for i, s in enumerate(sources, start=1):
        title = s.get("title", "")
        url = s.get("url", "")
        content = s.get("content", "") or s.get("snippet", "")
        web_context_parts.append(f"[{i}] {title}\nURL: {url}\nCONTENT: {content}\n")

    web_context = "\n\n".join(web_context_parts)

    answer_msg = (WEB_ANSWER_PROMPT | qa_llm).invoke({"question": question, "web_context": web_context})
    answer_text = getattr(answer_msg, "content", str(answer_msg))

    return answer_text, sources


# ---------------- Main Answer API ----------------
def answer_question(
    *,
    graph: Neo4jGraph,
    neo4j_url: str,
    neo4j_username: str,
    neo4j_password: str,
    tavily_api_key: str,
    groq_llm_for_qa,
    groq_llm_for_judge,
    question: str,
) -> Dict[str, Any]:
    """
    Flow:
    - Ensure WikiChunk embeddings exist
    - Vector retrieval first (WikiChunk evidence)
    - If structured: cypher chain
    - Always judge on retrieved context
    - If not answerable: web fallback + citations + store evidence
    """

    # 0) Ensure embeddings exist for WikiChunk (batch)
    embeddings = make_embeddings()
    try:
        embedded_now = ensure_wikichunk_embeddings(graph, embeddings, batch_size=200)
    except Exception:
        embedded_now = 0

    # 1) Vector Retrieval (WikiChunk)
    vector_index = make_wikichunk_vector_index(neo4j_url, neo4j_username, neo4j_password, embeddings)
    retriever = vector_index.as_retriever(search_kwargs={"k": 8})

    docs = retriever.get_relevant_documents(question)
    context = "\n\n".join([d.page_content for d in docs]) if docs else ""

    # 2) Structured question → Cypher chain (uses structured KG)
    cypher_answer = None
    cypher_trace = None

    if is_structured_question(question):
        try:
            graph.refresh_schema()
            cypher_chain = GraphCypherQAChain.from_llm(
                cypher_llm=groq_llm_for_qa,
                qa_llm=groq_llm_for_qa,
                graph=graph,
                verbose=False,
                allow_dangerous_requests=True,
            )
            cypher_answer = cypher_chain.run(question)
            cypher_trace = "cypher_chain_used"
        except Exception as e:
            cypher_trace = f"cypher_failed: {e}"

    if cypher_answer and isinstance(cypher_answer, str) and cypher_answer.strip():
        return {
            "source": "kg_cypher",
            "answer": cypher_answer,
            "citations": [],
            "judge": {"answerable": True, "reason": "Cypher answered", "missing": ""},
            "debug": {"cypher": cypher_trace, "embedded_now": embedded_now, "ctx_len": len(context)},
        }

    # 3) Judge
    judge = run_answerability_judge(groq_llm_for_judge, question, context)

    # 4) KG answer if judge says answerable
    if judge.get("answerable") is True and len(context) > 200:
        qa_chain = RetrievalQA.from_chain_type(
            llm=groq_llm_for_qa,
            chain_type="stuff",
            retriever=retriever,
        )
        final = qa_chain.run(question)
        return {
            "source": "kg_vector",
            "answer": final,
            "citations": [],
            "judge": judge,
            "debug": {"embedded_now": embedded_now, "ctx_len": len(context)},
        }

    # 5) Web fallback
    web_answer, sources = web_fallback_answer(tavily_api_key, groq_llm_for_qa, question)

    # Store evidence back into Neo4j (incremental learning)
    try:
        store_web_evidence(graph, sources)
        # Optional: index web evidence too (commented; enable if you want web evidence retrieval later)
        # _ = make_web_vector_index(neo4j_url, neo4j_username, neo4j_password, embeddings)
    except Exception:
        pass

    citations_text = format_citations(sources)

    return {
        "source": "web",
        "answer": web_answer + ("\n\nSources:\n" + citations_text if citations_text else ""),
        "citations": sources,
        "judge": judge,
        "debug": {"embedded_now": embedded_now, "ctx_len": len(context)},
    }
