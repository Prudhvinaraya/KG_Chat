from tavily import TavilyClient
import os

client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

def web_search(question):
    results = client.search(query=question, max_results=3)
    return [{
        "content": r["content"],
        "source": r["url"]
    } for r in results["results"]]
