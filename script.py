import vertexai
from vertexai.preview import rag

# Configuration
PROJECT_ID = "project-2d22b660-2f2d-4069-809"
LOCATION = "europe-west9"          # ou "us-central1" si tu préfères
DISPLAY_NAME = "chatbot-rag-oujda"

vertexai.init(project=PROJECT_ID, location=LOCATION)

# Création du corpus
rag_corpus = rag.create_corpus(
    display_name=DISPLAY_NAME,
    description="Corpus pour mon chatbot avec PDFs depuis Google Drive"
)

print("Corpus créé avec succès !")
print(f"Nom du corpus : {rag_corpus.name}")
# → Ça affichera exactement : projects/535293340504/locations/europe-west9/ragCorpora/4611686018427387904