import vertexai
from vertexai.preview import rag

PROJECT_ID = "project-2d22b660-2f2d-4069-809"
LOCATION = "europe-west9"

vertexai.init(project=PROJECT_ID, location=LOCATION)

CORPUS_NAME = "projects/535293340504/locations/europe-west9/ragCorpora/4611686018427387904"

# Ton dossier Drive
FOLDER_ID = "1ToNQv_PMtb7Nmk2Vk_rp7y6iGBgDw8oI"
folder_path = f"https://drive.google.com/drive/folders/{FOLDER_ID}"

rag.import_files(
    corpus_name=CORPUS_NAME,
    paths=[folder_path],               # ← tout le dossier en une ligne
    chunk_size=512,                    # adapte si tes docs sont très longs/courts
    chunk_overlap=128,
)

print("Import lancé ! Attends 5-60 min selon la taille.")
print("Vérifie ici : https://console.cloud.google.com/vertex-ai/rag?project=project-2d22b660-2f2d-4069-809")
print("Regarde l'onglet 'Files' ou 'Import status' dans ton corpus.")