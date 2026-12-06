import vertexai
from google.cloud import aiplatform

# Initialisation
vertexai.init(project="project-2d22b660-2f2d-4069-809", location="europe-west9")

# Ton endpoint resource name (copie-colle exactement depuis la console ou tes logs précédents)
ENDPOINT_RESOURCE_NAME = "projects/535293340504/locations/europe-west9/indexEndpoints/7497807284316143616"

print("=== TEST STATUT DÉPLOIEMENT – VERSION 3 (sans reload/refresh) ===")
print(f"Endpoint vérifié : {ENDPOINT_RESOURCE_NAME}")
print("-" * 80)

try:
    # On recrée l'objet à chaque fois → ça force la récupération des données fraîches
    endpoint = aiplatform.MatchingEngineIndexEndpoint(ENDPOINT_RESOURCE_NAME)
    
    # Infos générales
    print(f"Nom affiché              : {endpoint.display_name or 'Non défini'}")
    print(f"État global de l'endpoint : {endpoint.state}")
    print(f"Créé le                  : {endpoint.create_time}")
    print(f"Public endpoint          : {endpoint.public_endpoint_enabled}")
    print(f"Description              : {endpoint.description or 'Aucune'}")
    
    print("\n" + "=" * 80)
    print("STATUT DES INDEXS DÉPLOYÉS")
    print("-" * 80)
    
    deployed_indexes = endpoint.deployed_indexes
    
    if not deployed_indexes:
        print("❌ Aucun index déployé détecté sur cet endpoint.")
        print("→ Soit le déploiement n'a pas encore commencé,")
        print("→ soit il a échoué silencieusement,")
        print("→ soit l'endpoint est vide.")
        print("→ Vérifie manuellement dans la console.")
    else:
        for deployed in deployed_indexes:
            print(f"Deployed Index ID    : {deployed.id}")
            print(f"Index source         : {deployed.index}")
            print(f"État actuel          : {deployed.state}")
            print(f"Min replicas         : {deployed.min_replica_count}")
            print(f"Max replicas         : {deployed.max_replica_count}")
            print(f"Dernière mise à jour : {deployed.update_time}")
            print("-" * 60)
            
            if deployed.state == "ACTIVE":
                print("✅ SUCCÈS : L'index est déployé et complètement actif !")
                print("Tu peux maintenant upsert des vectors et tester des queries.")
            elif deployed.state == "DEPLOYING":
                print("⏳ En cours de déploiement – Attends encore 5-30 min")
                print("Relance ce script périodiquement.")
            elif deployed.state in ["FAILED", "CANCELLED"]:
                print("❌ ÉCHEC DU DÉPLOIEMENT")
                print("→ Supprime cet endpoint et recrée-le si besoin.")
            else:
                print("État inconnu :", deployed.state)

except Exception as e:
    print("Erreur pendant l'exécution :")
    print(str(e))
    print("\nConseils de dépannage :")
    print("1. Vérifie que l'ID de l'endpoint est 100% correct (copie depuis la console)")
    print("2. Va directement ici :")
    print("   https://console.cloud.google.com/vertex-ai/matching-engine/index-endpoints/7497807284316143616?project=project-2d22b660-2f2d-4069-809")
    print("3. Regarde la section 'Deployed indexes' → colonne État")

print("\nFin du test. Relance le script toutes les 5-10 min tant que c'est en DEPLOYING.")