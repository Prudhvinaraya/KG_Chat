from dotenv import load_dotenv
import os
from langchain_neo4j import Neo4jGraph

load_dotenv()

AURA_INSTANCENAME = os.environ["AURA_INSTANCENAME"]
NEO4J_URI = os.environ["NEO4J_URI"]
NEO4J_USERNAME = os.environ["NEO4J_USERNAME"]
NEO4J_PASSWORD = os.environ["NEO4J_PASSWORD"]
AUTH = (NEO4J_USERNAME, NEO4J_PASSWORD)


kg = Neo4jGraph(
    url=NEO4J_URI,
    username=NEO4J_USERNAME,
    password=NEO4J_PASSWORD,
)

# 1. Count total nodes in the graph
print("\n===== BASIC STATISTICS =====\n")
cypher = """
  MATCH (n) 
  RETURN count(n) as numberOfNodes
  """

result = kg.query(cypher)
print(f"Total nodes in the graph: {result[0]['numberOfNodes']}")


# 2. Count travelers
cypher = """
  MATCH (n:Traveler) 
  RETURN count(n) AS numberOfTravelers
  """
res = kg.query(cypher)
print(f"Total Travelers: {res[0]['numberOfTravelers']}")


# 3. Count destinations
cypher = """
  MATCH (n:Destination) 
  RETURN count(n) AS numberOfDestinations
  """
res = kg.query(cypher)
print(f"Total Destinations: {res[0]['numberOfDestinations']}")


# 4. Count trips
cypher = """
  MATCH (n:Trip) 
  RETURN count(n) AS numberOfTrips
  """
res = kg.query(cypher)
print(f"Total Trips: {res[0]['numberOfTrips']}")


# 5. Get all travelers
print("\n===== ALL TRAVELERS =====\n")
cypher = """
  MATCH (t:Traveler) 
  RETURN t.name AS TravelerName, t.age AS Age, t.gender AS Gender, t.nationality AS Nationality
  """
res = kg.query(cypher)
print("Travelers:")
for r in res:
    print(f"  {r['TravelerName']}, Age: {r['Age']}, Gender: {r['Gender']}, Nationality: {r['Nationality']}")


# 6. Get all destinations
print("\n===== ALL DESTINATIONS =====\n")
cypher = """
  MATCH (d:Destination) 
  RETURN d.name AS DestinationName
  """
res = kg.query(cypher)
print("Destinations:")
for r in res:
    print(f"  {r['DestinationName']}")


# 7. Get all accommodation types
print("\n===== ALL ACCOMMODATION TYPES =====\n")
cypher = """
  MATCH (a:Accommodation) 
  RETURN DISTINCT a.type AS AccommodationType
  """
res = kg.query(cypher)
print("Accommodation Types:")
for r in res:
    print(f"  {r['AccommodationType']}")


# 8. Get all transportation types
print("\n===== ALL TRANSPORTATION TYPES =====\n")
cypher = """
  MATCH (t:Transportation) 
  RETURN DISTINCT t.type AS TransportationType
  """
res = kg.query(cypher)
print("Transportation Types:")
for r in res:
    print(f"  {r['TransportationType']}")


# 9. List all trips taken by a specific traveler
print("\n===== TRIPS BY TRAVELER =====\n")
cypher = """
  MATCH (tr:Traveler {name: 'John Smith'})-[:TAKES_TRIP]->(t:Trip)-[:TRAVELS_TO]->(d:Destination)
  RETURN d.name AS Destination, t.start_date AS StartDate, t.end_date AS EndDate, t.duration AS Duration
  """
res = kg.query(cypher)
print("Trips taken by John Smith:")
for r in res:
    print(f"  {r['Destination']} ({r['Duration']} days) - {r['StartDate']} to {r['EndDate']}")


# 10. Find all trips to a specific destination
print("\n===== TRIPS TO A SPECIFIC DESTINATION =====\n")
cypher = """
  MATCH (t:Trip)-[:TRAVELS_TO]->(d:Destination {name: 'London, UK'})<-[:TRAVELS_TO]-(trip:Trip)<-[:TAKES_TRIP]-(traveler:Traveler)
  RETURN traveler.name AS TravelerName, trip.duration AS Duration
  """
res = kg.query(cypher)
print("Travelers who visited London, UK:")
for r in res:
    print(f"  {r['TravelerName']} - {r['Duration']} days")


# 11. Find trips by a specific age group and get accommodation details
print("\n===== TRIPS BY AGE GROUP (20-30) WITH ACCOMMODATION =====\n")
cypher = """
  MATCH (tr:Traveler)-[:TAKES_TRIP]->(t:Trip)-[:TRAVELS_TO]->(d:Destination),
        (t)-[:USES_ACCOMMODATION]->(a:Accommodation)
  WHERE tr.age >= 20 AND tr.age <= 30
  RETURN tr.name AS TravelerName, tr.age AS Age, d.name AS Destination, a.type AS AccommodationType, a.cost AS Cost
  """
res = kg.query(cypher)
print("Trips by travelers aged 20-30:")
for r in res:
    print(f"  {r['TravelerName']} ({r['Age']}) in {r['Destination']} - {r['AccommodationType']} (${r['Cost']})")


# 12. Find the most expensive accommodation types
print("\n===== MOST EXPENSIVE ACCOMMODATION TYPES =====\n")
cypher = """
  MATCH (a:Accommodation)
  RETURN a.type AS AccommodationType, a.cost AS Cost
  ORDER BY a.cost DESC
  LIMIT 5
  """
res = kg.query(cypher)
print("Most expensive accommodations:")
for r in res:
    print(f"  {r['AccommodationType']} - ${r['Cost']}")


# 13. Find the most expensive transportation types
print("\n===== MOST EXPENSIVE TRANSPORTATION TYPES =====\n")
cypher = """
  MATCH (t:Transportation)
  RETURN t.type AS TransportationType, t.cost AS Cost
  ORDER BY t.cost DESC
  """
res = kg.query(cypher)
print("Transportation costs:")
for r in res:
    print(f"  {r['TransportationType']} - ${r['Cost']}")


# 14. Find trips by nationality
print("\n===== TRIPS BY NATIONALITY =====\n")
cypher = """
  MATCH (tr:Traveler {nationality: 'American'})-[:TAKES_TRIP]->(t:Trip)-[:TRAVELS_TO]->(d:Destination)
  RETURN tr.name AS TravelerName, d.name AS Destination, t.duration AS Duration
  """
res = kg.query(cypher)
print("Trips taken by American travelers:")
for r in res:
    print(f"  {r['TravelerName']} to {r['Destination']} ({r['Duration']} days)")


# 15. Find long trips (duration > 7 days)
print("\n===== LONG TRIPS (> 7 DAYS) =====\n")
cypher = """
  MATCH (t:Trip)-[:TRAVELS_TO]->(d:Destination)<-[:TRAVELS_TO]-(trip:Trip)<-[:TAKES_TRIP]-(traveler:Traveler)
  WHERE toInteger(trip.duration) > 7
  RETURN traveler.name AS TravelerName, d.name AS Destination, trip.duration AS Duration
  """
res = kg.query(cypher)
print("Trips longer than 7 days:")
for r in res:
    print(f"  {r['TravelerName']} in {r['Destination']} ({r['Duration']} days)")


# 16. Find trips by gender
print("\n===== TRIPS BY GENDER =====\n")
cypher = """
  MATCH (tr:Traveler {gender: 'Female'})-[:TAKES_TRIP]->(t:Trip)-[:TRAVELS_TO]->(d:Destination)
  RETURN tr.name AS TravelerName, d.name AS Destination, t.duration AS Duration
  """
res = kg.query(cypher)
print("Trips taken by Female travelers:")
for r in res:
    print(f"  {r['TravelerName']} to {r['Destination']} ({r['Duration']} days)")


# 17. Complex query: Find travelers who took long trips and stayed in expensive accommodations
print("\n===== LONG TRIPS WITH EXPENSIVE ACCOMMODATIONS =====\n")
cypher = """
  MATCH (tr:Traveler)-[:TAKES_TRIP]->(t:Trip)-[:TRAVELS_TO]->(d:Destination),
        (t)-[:USES_ACCOMMODATION]->(a:Accommodation)
  WHERE toInteger(t.duration) >= 7 AND toInteger(a.cost) >= 1000
  RETURN tr.name AS TravelerName, d.name AS Destination, t.duration AS Duration, a.type AS AccommodationType, a.cost AS Cost
  ORDER BY a.cost DESC
  """
res = kg.query(cypher)
print("Long trips (>=7 days) with expensive accommodations (>=1000):")
for r in res:
    print(f"  {r['TravelerName']} in {r['Destination']} - {r['AccommodationType']} ${r['Cost']} ({r['Duration']} days)")


# 18. Find all trips with both transportation and accommodation details
print("\n===== TRIPS WITH FULL DETAILS =====\n")
cypher = """
  MATCH (tr:Traveler)-[:TAKES_TRIP]->(t:Trip)-[:TRAVELS_TO]->(d:Destination),
        (t)-[:USES_ACCOMMODATION]->(a:Accommodation),
        (t)-[:USES_TRANSPORTATION]->(tran:Transportation)
  RETURN tr.name AS TravelerName, d.name AS Destination, a.type AS Accommodation, tran.type AS Transportation
  LIMIT 5
  """
res = kg.query(cypher)
print("Sample trips with accommodation and transportation:")
for r in res:
    print(f"  {r['TravelerName']} in {r['Destination']} - Staying: {r['Accommodation']}, Travel: {r['Transportation']}")
