import requests
import json

def test_api():
    base_url = "http://localhost:8000"
    
    # Test health endpoint
    health = requests.get(f"{base_url}/health")
    print("Health check:", health.json())
    
    # Test recommendation
    test_queries = [
        "java developer team collaboration under 40 minutes",
        "python sql javascript test package",
        "communication and teamwork skills"
    ]
    
    for query in test_queries:
        print(f"\n🔍 Testing: {query}")
        response = requests.get(
            f"{base_url}/recommend",
            params={"query": query, "k": 3}
        )
        if response.status_code == 200:
            data = response.json()
            print(f"Found {len(data['recommendations'])} recommendations")
            for rec in data['recommendations']:
                print(f"  - {rec['name']} (Score: {rec['relevance_score']:.3f})")
        else:
            print(f"Error: {response.status_code}")

if __name__ == "__main__":
    test_api()