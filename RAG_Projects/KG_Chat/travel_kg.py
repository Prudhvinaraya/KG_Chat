import csv
from dotenv import load_dotenv
import os
from neo4j import GraphDatabase

# Load environment variables from .env file
load_dotenv()

# Get environment variables
AURA_INSTANCENAME = os.environ["AURA_INSTANCENAME"]
NEO4J_URI = os.environ["NEO4J_URI"]
NEO4J_USERNAME = os.environ["NEO4J_USERNAME"]
NEO4J_PASSWORD = os.environ["NEO4J_PASSWORD"]
AUTH = (NEO4J_USERNAME, NEO4J_PASSWORD)


# Function to connect and run a Cypher query
def execute_query(driver, cypher_query, parameters=None):
    try:
        with driver.session() as session:
            result = session.run(cypher_query, parameters)
            result.consume()  # Consume the result to ensure it's executed
    except Exception as e:
        print(f"Error executing query: {e}")
        print(f"Query: {cypher_query}")
        print(f"Parameters: {parameters}")


# Function to create traveler nodes
def create_traveler_node(driver, traveler_name, traveler_age, traveler_gender, traveler_nationality):
    print(f"Creating traveler node: {traveler_name}")
    create_traveler_query = """
    MERGE (t:Traveler {name: $traveler_name, age: $traveler_age, gender: $traveler_gender, nationality: $traveler_nationality})
    """
    parameters = {
        "traveler_name": traveler_name,
        "traveler_age": traveler_age,
        "traveler_gender": traveler_gender,
        "traveler_nationality": traveler_nationality,
    }
    execute_query(driver, create_traveler_query, parameters)


# Function to create destination nodes
def create_destination_node(driver, destination):
    print(f"Creating destination node: {destination}")
    create_destination_query = """
    MERGE (d:Destination {name: $destination})
    """
    parameters = {"destination": destination}
    execute_query(driver, create_destination_query, parameters)


# Function to create accommodation nodes
def create_accommodation_node(driver, accommodation_type, accommodation_cost):
    print(f"Creating accommodation node: {accommodation_type}")
    create_accommodation_query = """
    MERGE (a:Accommodation {type: $accommodation_type, cost: $accommodation_cost})
    """
    parameters = {
        "accommodation_type": accommodation_type,
        "accommodation_cost": accommodation_cost,
    }
    execute_query(driver, create_accommodation_query, parameters)


# Function to create transportation nodes
def create_transportation_node(driver, transportation_type, transportation_cost):
    print(f"Creating transportation node: {transportation_type}")
    create_transportation_query = """
    MERGE (tr:Transportation {type: $transportation_type, cost: $transportation_cost})
    """
    parameters = {
        "transportation_type": transportation_type,
        "transportation_cost": transportation_cost,
    }
    execute_query(driver, create_transportation_query, parameters)


# Function to create trip nodes
def create_trip_node(driver, trip_id, start_date, end_date, duration):
    print(f"Creating trip node: Trip {trip_id}")
    create_trip_query = """
    MERGE (tr:Trip {trip_id: $trip_id, start_date: $start_date, end_date: $end_date, duration: $duration})
    """
    parameters = {
        "trip_id": trip_id,
        "start_date": start_date,
        "end_date": end_date,
        "duration": duration,
    }
    execute_query(driver, create_trip_query, parameters)


# Function to create relationships
def create_relationships(driver, trip_id, traveler_name, destination, accommodation_type, transportation_type):
    print(f"Creating relationships for Trip {trip_id}")
    create_relationships_query = """
    MATCH (tr:Trip {trip_id: $trip_id}), (t:Traveler {name: $traveler_name})
    MERGE (t)-[:TAKES_TRIP]->(tr)
    WITH tr
    MATCH (tr), (d:Destination {name: $destination})
    MERGE (tr)-[:TRAVELS_TO]->(d)
    WITH tr
    MATCH (tr), (a:Accommodation {type: $accommodation_type})
    MERGE (tr)-[:USES_ACCOMMODATION]->(a)
    WITH tr
    MATCH (tr), (t:Transportation {type: $transportation_type})
    MERGE (tr)-[:USES_TRANSPORTATION]->(t)
    """
    parameters = {
        "trip_id": trip_id,
        "traveler_name": traveler_name,
        "destination": destination,
        "accommodation_type": accommodation_type,
        "transportation_type": transportation_type,
    }
    execute_query(driver, create_relationships_query, parameters)


# Main function to read the CSV file and populate the graph
def main():
    driver = GraphDatabase.driver(NEO4J_URI, auth=AUTH)

    csv_path = os.path.join(os.path.dirname(__file__), "Travel details dataset.csv")

    with open(csv_path, mode="r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        print("Reading CSV file...")

        for row in reader:
            trip_id = row["Trip ID"]
            destination = row["Destination"]
            start_date = row["Start date"]
            end_date = row["End date"]
            duration = row["Duration (days)"]
            traveler_name = row["Traveler name"]
            traveler_age = row["Traveler age"]
            traveler_gender = row["Traveler gender"]
            traveler_nationality = row["Traveler nationality"]
            accommodation_type = row["Accommodation type"]
            accommodation_cost = row["Accommodation cost"]
            transportation_type = row["Transportation type"]
            transportation_cost = row["Transportation cost"]

            create_traveler_node(driver, traveler_name, traveler_age, traveler_gender, traveler_nationality)
            create_destination_node(driver, destination)
            create_accommodation_node(driver, accommodation_type, accommodation_cost)
            create_transportation_node(driver, transportation_type, transportation_cost)
            create_trip_node(driver, trip_id, start_date, end_date, duration)
            create_relationships(driver, trip_id, traveler_name, destination, accommodation_type, transportation_type)

    driver.close()
    print("Travel graph populated successfully!")


# Run the main function
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()
