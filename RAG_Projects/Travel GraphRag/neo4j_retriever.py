# neo4j_retriever.py (NVIDIA NIM Hybrid Retrieval - NO OpenAI, NO torch)

import os
from typing import List, Dict
from neo4j import GraphDatabase
from openai import OpenAI


def _nim_client() -> OpenAI:
    api_key = os.getenv("NVIDIA_API_KEY")
    base_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    if not api_key:
        raise EnvironmentError("Set NVIDIA_API_KEY in .env")
    return OpenAI(api_key=api_key, base_url=base_url)


def _nim_query_embedding(query: str) -> List[float]:
    """
    Query embedding using the SAME model used at ingestion.
    """
    model = os.getenv(
        "NVIDIA_EMBED_MODEL",
        "nvidia/llama-3.2-nemoretriever-300m-embed-v2"
    )
    client = _nim_client()

    resp = client.embeddings.create(
        input=[query],
        model=model,
        encoding_format="float",
        extra_body={"input_type": "query", "truncate": "NONE"}
    )
    return resp.data[0].embedding


class Neo4jHybridRetriever:
    def __init__(self):
        self.uri = os.getenv("NEO4J_URI")
        self.user = os.getenv("NEO4J_USER")
        self.pwd = os.getenv("NEO4J_PASSWORD")
        self.db = os.getenv("NEO4J_DATABASE", "neo4j")

        if not self.uri or not self.user or not self.pwd:
            raise EnvironmentError("Set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD in .env")

        self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.pwd))

    def close(self):
        self.driver.close()

    def hybrid_chunks(self, query: str, top_k: int = 6) -> List[Dict]:
        """
        Hybrid retrieval using:
          - fulltext index: chunk_fulltext
          - vector index:   chunk_embedding
        Assumes embeddings are already stored in Neo4j on Chunk.embedding.
        """
        qemb = _nim_query_embedding(query)

        cypher = """
        // keyword
        CALL db.index.fulltext.queryNodes("chunk_fulltext", $query) YIELD node, score
        WITH collect({id: node.id, text: node.text, url: node.url, kw: score})[0..$top_k] AS kw_hits

        // vector
        CALL db.index.vector.queryNodes("chunk_embedding", $top_k, $qemb) YIELD node, score
        WITH kw_hits, collect({id: node.id, text: node.text, url: node.url, vec: score}) AS vec_hits

        WITH kw_hits + vec_hits AS hits
        UNWIND hits AS h
        WITH h.id AS id,
             head(collect(h.text)) AS text,
             head(collect(h.url)) AS url,
             max(coalesce(h.kw, 0))  AS kw,
             max(coalesce(h.vec, 0)) AS vec
        WITH id, text, url, (0.55*vec + 0.45*kw) AS score
        ORDER BY score DESC
        RETURN id AS chunk_id, text, url, score
        LIMIT $top_k
        """

        with self.driver.session(database=self.db) as session:
            rows = session.run(
                cypher,
                query=query,
                top_k=top_k,
                qemb=qemb
            )
            return [dict(r) for r in rows]

    def expand_facts(self, chunk_ids: List[str], limit: int = 30) -> List[Dict]:
        cypher = """
        MATCH (c:Chunk)
        WHERE c.id IN $chunk_ids
        OPTIONAL MATCH (c)-[:MENTIONS]->(e:Entity)
        OPTIONAL MATCH (e)-[r]->(n:Entity)
        RETURN c.id AS chunk_id,
               c.url AS url,
               collect(DISTINCT {src: e.name, rel: type(r), tgt: n.name})[0..$limit] AS facts
        """
        with self.driver.session(database=self.db) as session:
            rows = session.run(cypher, chunk_ids=chunk_ids, limit=limit)
            return [dict(r) for r in rows]

    @staticmethod
    def build_evidence(chunks: List[Dict], expansions: List[Dict]) -> Dict:
        exp_map = {e["chunk_id"]: e for e in expansions}

        citations = []
        evidence_lines = []

        for i, ch in enumerate(chunks, start=1):
            cid = ch["chunk_id"]
            url = ch.get("url", "")
            citations.append(f"[{i}] {url} (chunk_id={cid})")

            evidence_lines.append(f"[{i}] SOURCE: {url} | chunk_id={cid}")
            evidence_lines.append((ch.get("text") or "")[:1200])

            facts = exp_map.get(cid, {}).get("facts", [])
            if facts:
                evidence_lines.append("KG_FACTS:")
                for f in facts[:15]:
                    if f and f.get("src") and f.get("rel") and f.get("tgt"):
                        evidence_lines.append(f"- {f['src']} --{f['rel']}--> {f['tgt']}")
            evidence_lines.append("")

        return {
            "fact_block": "\n".join(evidence_lines).strip(),
            "citations": "\n".join(citations).strip()
        }
