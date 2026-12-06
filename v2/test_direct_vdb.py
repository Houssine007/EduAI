"""
test_direct_vdb.py – Diagnostic
Test de connexion directe à Vertex AI Vector Search (sans LangChain)
"""

import vertexai
from google.cloud import aiplatform
from google.cloud.aiplatform.matching_engine.matching_engine_index_endpoint import MatchingEngineIndexEndpoint

PROJECT_ID             = "project-2d22b660-2f2d-4069-809"
LOCATION               = "europe-west9"
ENDPOINT_RESOURCE_NAME = "projects/535293340504/locations/europe-west9/indexEndpoints/7497807284316143616"

def main():
    print(f"--- Diagnostic Vertex AI SDK ---")
    vertexai.init(project=PROJECT_ID, location=LOCATION)

    try:
        print(f"📡 Récupération de l'endpoint : {ENDPOINT_RESOURCE_NAME}")
        my_index_endpoint = MatchingEngineIndexEndpoint(ENDPOINT_RESOURCE_NAME)
        
        print(f"✅ Endpoint récupéré : {my_index_endpoint.display_name}")
        print(f"   Public Endpoint Domain : {my_index_endpoint.public_endpoint_domain_name}")
        
        print(f"\n📑 Liste des index déployés sur cet endpoint :")
        for d_index in my_index_endpoint.deployed_indexes:
            print(f"   - ID : {d_index.id}")
            print(f"     Index : {d_index.index}")
            print(f"     Display Name : {d_index.display_name}\n")

        if not my_index_endpoint.deployed_indexes:
            print("   ⚠️ Aucun index déployé trouvé.")
            return

        # Utilise le premier ID trouvé pour le test
        target_id = my_index_endpoint.deployed_indexes[0].id
        print(f"🔍 Test de 'find_neighbors' avec l'ID trouvé : {target_id}...")
        dummy_vector = [0.1] * 1024
        
        response = my_index_endpoint.find_neighbors(
            deployed_index_id=target_id,
            queries=[dummy_vector],
            num_neighbors=1
        )
        print(f"✅ Succès ! {len(response)} résultat(s) trouvé(s).")

    except Exception as e:
        print(f"❌ Erreur directe : {e}")

if __name__ == "__main__":
    main()
