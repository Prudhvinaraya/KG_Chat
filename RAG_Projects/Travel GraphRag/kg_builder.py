import json
import re
import uuid
from typing import List, Optional, Dict, Any

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_neo4j import Neo4jGraph

from utils import now_iso


# -------------------- Store Wikipedia chunks as evidence --------------------
def store_wiki_chunk(graph: Neo4jGraph, url: str, content: str) -> str:
    cid = str(uuid.uuid4())
    graph.query(
        """
        CREATE (c:WikiChunk {id:$id})
        SET c.url=$url, c.content=$content, c.created_at=$now
        """,
        params={"id": cid, "url": url, "content": content, "now": now_iso()},
    )
    return cid


# -------------------- Chunking --------------------
def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 150) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_text(text)
    return [Document(page_content=c) for c in chunks if c.strip()]


# -------------------- Constraints --------------------
def ensure_constraints(graph: Neo4jGraph) -> None:
    constraints = [
        "CREATE CONSTRAINT destination_name IF NOT EXISTS FOR (n:Destination) REQUIRE n.name IS UNIQUE",
        "CREATE CONSTRAINT attraction_name IF NOT EXISTS FOR (n:Attraction) REQUIRE n.name IS UNIQUE",
        "CREATE CONSTRAINT cuisine_name IF NOT EXISTS FOR (n:Cuisine) REQUIRE n.name IS UNIQUE",
        "CREATE CONSTRAINT activity_name IF NOT EXISTS FOR (n:Activity) REQUIRE n.name IS UNIQUE",
        "CREATE CONSTRAINT season_name IF NOT EXISTS FOR (n:Season) REQUIRE n.name IS UNIQUE",
        "CREATE CONSTRAINT transport_name IF NOT EXISTS FOR (n:Transport) REQUIRE n.name IS UNIQUE",

        "CREATE CONSTRAINT websource_url IF NOT EXISTS FOR (s:WebSource) REQUIRE s.url IS UNIQUE",
        "CREATE CONSTRAINT webchunk_id IF NOT EXISTS FOR (c:WebChunk) REQUIRE c.id IS UNIQUE",

        # ✅ New: wiki chunk id unique
        "CREATE CONSTRAINT wikichunk_id IF NOT EXISTS FOR (c:WikiChunk) REQUIRE c.id IS UNIQUE",
    ]
    for q in constraints:
        try:
            graph.query(q)
        except Exception:
            pass


# -------------------- Groq-safe triple prompt --------------------
TRIPLE_PROMPT = """You are a strict travel knowledge extractor.

Allowed node types (use ONLY these exact labels):
Destination, Attraction, Cuisine, Activity, Season, Transport

Allowed relationship types (use ONLY these exact types):
HAS_ATTRACTION, LOCATED_IN, FAMOUS_FOR_FOOD, POPULAR_ACTIVITY, BEST_VISIT_IN, REACHABLE_BY

Rules:
- Output MUST be valid JSON only. No markdown, no extra text.
- Nodes must be unique by (type,name).
- Use short canonical names.
- If a fact doesn't fit allowed types/relations, DROP IT.
- If you find nothing relevant, return empty arrays.

Return JSON schema exactly:
{{
  "nodes": [{{"name":"...", "type":"Destination|Attraction|Cuisine|Activity|Season|Transport", "description":"optional"}}],
  "relationships": [{{"source":"...", "source_type":"...", "target":"...", "target_type":"...", "type":"HAS_ATTRACTION|LOCATED_IN|FAMOUS_FOR_FOOD|POPULAR_ACTIVITY|BEST_VISIT_IN|REACHABLE_BY"}}]
}}

TEXT:
{text}
"""


def _safe_json_only(s: str) -> Dict[str, Any]:
    s = (s or "").strip()
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if m:
        s = m.group(0)
    return json.loads(s)


def extract_triples(llm, text: str) -> Dict[str, Any]:
    resp = llm.invoke(TRIPLE_PROMPT.format(text=text))
    content = getattr(resp, "content", str(resp))
    return _safe_json_only(content)


# -------------------- Neo4j Writes --------------------
def _merge_node(graph: Neo4jGraph, label: str, name: str, desc: str = "") -> None:
    graph.query(
        f"""
        MERGE (n:{label}:Entity {{name:$name}})
        ON CREATE SET n.description = $desc
        """,
        params={"name": name, "desc": desc},
    )


def _merge_rel(
    graph: Neo4jGraph,
    src_label: str,
    src_name: str,
    rel: str,
    tgt_label: str,
    tgt_name: str
) -> None:
    graph.query(
        f"""
        MATCH (a:{src_label}:Entity {{name:$src}})
        MATCH (b:{tgt_label}:Entity {{name:$tgt}})
        MERGE (a)-[r:{rel}]->(b)
        """,
        params={"src": src_name, "tgt": tgt_name},
    )


# -------------------- Main build --------------------
def build_kg_from_text(
    graph: Neo4jGraph,
    llm_for_graph: object,
    text: str,
    wiki_url: str,  # ✅ required for chunk evidence
    allowed_nodes: Optional[List[str]] = None,
    allowed_relationships: Optional[List[str]] = None,
    max_chunks: int = 20,
) -> int:
    docs = chunk_text(text)[:max_chunks]

    for d in docs:
        # 1) Store raw evidence chunk in Neo4j (this is what fixes your "always web" issue)
        store_wiki_chunk(graph, wiki_url, d.page_content)

        # 2) Extract triples and store structured KG
        data = extract_triples(llm_for_graph, d.page_content)
        nodes = data.get("nodes", []) or []
        rels = data.get("relationships", []) or []

        for n in nodes:
            ntype = (n.get("type") or "").strip()
            name = (n.get("name") or "").strip()
            desc = (n.get("description") or "").strip()

            if allowed_nodes and ntype and ntype not in allowed_nodes:
                continue

            if ntype and name:
                _merge_node(graph, ntype, name, desc)

        for r in rels:
            st = (r.get("source_type") or "").strip()
            sn = (r.get("source") or "").strip()
            tt = (r.get("target_type") or "").strip()
            tn = (r.get("target") or "").strip()
            rt = (r.get("type") or "").strip()

            if allowed_relationships and rt and rt not in allowed_relationships:
                continue

            if st and sn and tt and tn and rt:
                _merge_rel(graph, st, sn, rt, tt, tn)

    return len(docs)
