# from db import run_cypher

# def parse_intent(question: str):
#     q = question.lower()

#     # Fetch allowed values from the graph (schema + data)
#     countries = {
#         r["name"].lower(): r["name"]
#         for r in run_cypher("MATCH (c:Country) RETURN c.name AS name")
#     }

#     seasons = {
#         r["name"].lower(): r["name"]
#         for r in run_cypher("MATCH (s:Season) RETURN s.name AS name")
#     }

#     country = next((v for k, v in countries.items() if k in q), None)
#     season = next((v for k, v in seasons.items() if k in q), None)

#     return {
#         "country": country,     # None if not in graph
#         "season": season,       # None if not in graph
#         "budget": any(w in q for w in ["budget", "cheap", "low cost"])
#     }
