import vertexai
from vertexai.preview import rag
from vertexai.preview.generative_models import GenerativeModel, Tool

# Tes configs (exactement les mêmes)
PROJECT_ID = "project-2d22b660-2f2d-4069-809"
LOCATION = "europe-west9"

vertexai.init(project=PROJECT_ID, location=LOCATION)

# Ton corpus (copie-colle depuis tes logs)
CORPUS_NAME = "projects/535293340504/locations/europe-west9/ragCorpora/4611686018427387904"

# Outil retrieval : il va chercher dans tes PDFs
retrieval_tool = Tool.from_retrieval(
    rag.Retrieval(
        source=rag.VertexRagStore(
            rag_corpora=[CORPUS_NAME],
            similarity_top_k=6,          # Récupère jusqu'à 6 passages pertinents
            vector_distance_threshold=0.65  # Ajuste entre 0.5 (plus de résultats) et 0.8 (plus précis)
        )
    )
)

# Modèle Gemini Flash (rapide, pas cher, très bon pour RAG en français)
model = GenerativeModel("gemini-2.5-flash", tools=[retrieval_tool])

# Pose une question sur tes fichiers (exemples adaptés à LeetCode ou EduAI)
question = """
Explique-moi en français les concepts clés pour un plan de communication lors d'une transition numérique qui apparaissent dans mes documents du dossier.
Ou réponds à cette question : C'est quoi un plan de communication ?
"""

response = model.generate_content(question)

print("Réponse personnalisée basée uniquement sur tes PDFs :")
print("--------------------------------------------------")
print(response.text)
print("--------------------------------------------------")