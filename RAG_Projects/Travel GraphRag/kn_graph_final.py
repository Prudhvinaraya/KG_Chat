# kn_graph_final.py (UPDATED - NVIDIA NIM embeddings, no OpenAI, no langchain, no torch)
import os
import uuid
import json
from dotenv import load_dotenv
from typing import List, Dict, Any
from neo4j import GraphDatabase
from groq import Groq

from openai import OpenAI  # OpenAI SDK, pointed to NVIDIA NIM

load_dotenv()


# -------------------- Neo4j --------------------
def _neo4j_driver():
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USER")
    pwd = os.getenv("NEO4J_PASSWORD")
    db = os.getenv("NEO4J_DATABASE", "neo4j")
    if not uri or not user or not pwd:
        raise ValueError("Set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD in .env")
    return GraphDatabase.driver(uri, auth=(user, pwd)), db


# -------------------- Groq (entities) --------------------
def _groq_client():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise ValueError("Set GROQ_API_KEY in .env")
    return Groq(api_key=key)


# -------------------- NVIDIA NIM (embeddings via OpenAI SDK) --------------------
def _nim_client():
    api_key = os.getenv("NVIDIA_API_KEY")
    base_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    if not api_key:
        raise ValueError("Set NVIDIA_API_KEY in .env")
    return OpenAI(api_key=api_key, base_url=base_url)


def _nim_embed(texts: List[str], input_type: str) -> List[List[float]]:
    """
    NVIDIA NIM expects:
      - input_type: "query" for user questions
      - input_type: "passage" for stored text chunks
    """
    if input_type not in ("query", "passage"):
        raise ValueError("input_type must be 'query' or 'passage'")

    model = os.getenv(
        "NVIDIA_EMBED_MODEL",
        "nvidia/llama-3.2-nemoretriever-300m-embed-v2"
    )

    client = _nim_client()
    resp = client.embeddings.create(
        model=model,
        input=texts,
        encoding_format="float",
        extra_body={"input_type": input_type, "truncate": "NONE"}
    )
    return [d.embedding for d in resp.data]



# -------------------- Chunking --------------------
def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 150) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
        if end == len(text):
            break
    return chunks


# -------------------- Indexes --------------------
def ensure_indexes(driver, db: str, vector_dims: int):
    """
    Create:
    - Fulltext index for keyword search
    - Vector index for embedding search
    """
    stmts = [
        """
        CREATE FULLTEXT INDEX chunk_fulltext IF NOT EXISTS
        FOR (c:Chunk) ON EACH [c.text, c.url, c.title]
        """,
        f"""
        CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS
        FOR (c:Chunk) ON (c.embedding)
        OPTIONS {{
          indexConfig: {{
            `vector.dimensions`: {vector_dims},
            `vector.similarity_function`: "cosine"
          }}
        }}
        """
    ]
    with driver.session(database=db) as s:
        for st in stmts:
            s.run(st)


# -------------------- Entity extraction --------------------
def extract_entities_from_chunk(groq: Groq, chunk: str) -> List[Dict[str, str]]:
    system = (
        "Extract travel-related entities from the text. "
        "Return ONLY valid JSON array (no markdown). "
        "Each item: {\"name\": \"...\", \"type\": \"...\"}. "
        "Allowed types: Destination, Accommodation, Transportation, Activity, Tour Package, "
        "Travel Agency, Traveler, Service, Event, Season, Budget, Visa, Weather, Reviews, Currency."
    )

    resp = groq.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=0,
        max_tokens=800,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"TEXT:\n{chunk}\n\nReturn JSON array only."},
        ],
    )

    content = (resp.choices[0].message.content or "").strip()

    try:
        data = json.loads(content)
        if isinstance(data, list):
            out = []
            for x in data:
                if isinstance(x, dict) and x.get("name") and x.get("type"):
                    out.append({"name": x["name"].strip(), "type": x["type"].strip()})
            return out
    except Exception:
        return []

    return []


# -------------------- Ingestion --------------------
def ingest_pages_to_neo4j(pages: List[Dict[str, Any]], extract_entities: bool = True):
    driver, db = _neo4j_driver()
    groq = _groq_client()

    # Probe vector dimension dynamically (IMPORTANT)
    probe_vec = _nim_embed(["dim_probe"], input_type="passage")[0]

    dims = len(probe_vec)

    ensure_indexes(driver, db, vector_dims=dims)

    with driver.session(database=db) as s:
        for page in pages:
            url = page["url"]
            title = page.get("title") or url
            text = page.get("text") or ""

            chunks = chunk_text(text)
            if not chunks:
                continue

            # Embed chunks in one batch (fast)
            embeddings = _nim_embed(chunks, input_type="passage")


            for idx, (ch, emb) in enumerate(zip(chunks, embeddings)):
                chunk_id = f"{uuid.uuid4().hex}_{idx}"

                # Store chunk + embedding
                s.run(
                    """
                    MERGE (c:Chunk {id: $id})
                    SET c.text = $text,
                        c.url = $url,
                        c.title = $title,
                        c.embedding = $embedding
                    """,
                    id=chunk_id,
                    text=ch,
                    url=url,
                    title=title,
                    embedding=emb
                )

                # Entities + mentions (optional but useful)
                if extract_entities:
                    entities = extract_entities_from_chunk(groq, ch)
                    for ent in entities:
                        s.run(
                            """
                            MERGE (e:Entity {name: $name})
                            SET e.type = $type
                            WITH e
                            MATCH (c:Chunk {id: $chunk_id})
                            MERGE (c)-[:MENTIONS]->(e)
                            """,
                            name=ent["name"],
                            type=ent["type"],
                            chunk_id=chunk_id
                        )

    driver.close()
