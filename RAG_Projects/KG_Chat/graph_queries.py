from db import run_cypher

def query_destinations(season=None, budget=False, country=None):
    cypher = """
    MATCH (d:Destination)
    OPTIONAL MATCH (d)-[:BEST_SEASON]->(s:Season)
    OPTIONAL MATCH (d)-[:LOCATED_IN]->(:City)-[:IN_COUNTRY]->(c:Country)
    OPTIONAL MATCH (d)-[:HAS_COST]->(cost:Cost)
    WHERE ($season IS NULL OR s.name = $season)
      AND ($country IS NULL OR c.name = $country)
      AND ($budget = false OR cost.level = 'Budget')
    RETURN d.name AS destination,
           s.name AS season,
           cost.average_cost AS cost
    """

    return run_cypher(cypher, {
        "season": season.capitalize() if season else None,
        "country": country,
        "budget": budget
    })
