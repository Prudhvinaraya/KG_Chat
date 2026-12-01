# nvidia_nim_client.py
import os
from typing import List
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

def nim_client() -> OpenAI:
    api_key = os.getenv("NVIDIA_API_KEY")
    base_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")

    if not api_key:
        raise ValueError("Set NVIDIA_API_KEY in .env")

    return OpenAI(api_key=api_key, base_url=base_url)


def nim_embed_documents(texts: List[str]) -> List[List[float]]:
    """
    Use this for INGESTION (Wikipedia chunks)
    """
    client = nim_client()
    model = os.getenv(
        "NVIDIA_EMBED_MODEL",
        "nvidia/llama-3.2-nemoretriever-300m-embed-v2"
    )

    resp = client.embeddings.create(
        model=model,
        input=texts,
        encoding_format="float",
        extra_body={
            "input_type": "document",
            "truncate": "NONE"
        }
    )

    return [d.embedding for d in resp.data]


def nim_embed_query(query: str) -> List[float]:
    """
    Use this for USER QUESTIONS
    """
    client = nim_client()
    model = os.getenv(
        "NVIDIA_EMBED_MODEL",
        "nvidia/llama-3.2-nemoretriever-300m-embed-v2"
    )

    resp = client.embeddings.create(
        model=model,
        input=[query],
        encoding_format="float",
        extra_body={
            "input_type": "query",
            "truncate": "NONE"
        }
    )

    return resp.data[0].embedding
