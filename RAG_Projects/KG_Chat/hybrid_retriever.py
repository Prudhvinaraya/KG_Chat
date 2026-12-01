from sentence_transformers import SentenceTransformer
from db import run_cypher

embedder = SentenceTransformer("all-MiniLM-L6-v2")

def keyword_search(query):
    return run_cypher("""
    CALL db.index.fulltext.queryNodes(
      'destinationIndex', $q
    )
    YIELD node, score
    RETURN node.name AS name, score
    """, {"q": query})

def vector_search(query):
    embedding = embedder.encode(query).tolist()
    return run_cypher("""
    CALL db.index.vector.queryNodes(
      'destinationEmbedding', 3, $embedding
    )
    YIELD node, score
    RETURN node.name AS name, score
    """, {"embedding": embedding})
