import vertexai
from google.cloud import aiplatform

vertexai.init(project="project-2d22b660-2f2d-4069-809", location="europe-west9")

# Ton index resource name (copié de l'étape 1)
INDEX_RESOURCE_NAME = "projects/535293340504/locations/europe-west9/indexes/4869569873652482048"

# Charge l'objet index (c'est obligatoire ici)
index = aiplatform.MatchingEngineIndex(INDEX_RESOURCE_NAME)

# Création de l'endpoint (si pas déjà fait, sinon commente cette partie)
endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
    display_name="j2s-endpoint-oujda",
    description="Endpoint pour retrieval J2S embeddings",
    public_endpoint_enabled=True
)

print("Endpoint créé !")
print("Endpoint resource name :", endpoint.resource_name)   #projects/535293340504/locations/europe-west9/indexEndpoints/7497807284316143616

# Déploiement : passe l'OBJET index, pas la string
deployed_index = endpoint.deploy_index(
    index=index,                        # ← ICI : l'objet, pas la string
    deployed_index_id="j2s_deployed_index_oujda",
    min_replica_count=1,
    max_replica_count=1
)

print("Déploiement lancé ! Attends 10-30 min (ou plus la première fois).")
print("Vérifie l'état dans la console Vertex AI → Vector Search → Endpoints")
print("Une fois 'Active', on passe à l'indexing des PDFs avec J2S.")