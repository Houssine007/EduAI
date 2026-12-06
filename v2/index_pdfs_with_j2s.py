"""
index_pdfs_with_j2s.py – Phase 1 & 2
Pipeline complète : PDFs → chunks → Jina v3 embeddings → Vertex AI Vector Search

Corrections par rapport à la version bloquée :
  - Batch réduit à 25 chunks (évite le quota MatchingEngineConcurrentIndexUpdateOperations)
  - Retry automatique avec backoff exponentiel sur chaque batch
  - Logs détaillés avec tqdm
  - Mode test (50 chunks) facilement commentable
"""

import time
import vertexai
from google.cloud import aiplatform
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import MatchingEngine
from tqdm import tqdm
import torch

torch.backends.cuda.matmul.allow_tf32 = False

# ─── Configuration GCP ───────────────────────────────────────────────────────
PROJECT_ID            = "project-2d22b660-2f2d-4069-809"
LOCATION              = "europe-west9"
GCS_BUCKET            = "j2s-rag-oujda-bucket"
INDEX_RESOURCE_NAME   = "projects/535293340504/locations/europe-west9/indexes/4869569873652482048"
ENDPOINT_RESOURCE_NAME = "projects/535293340504/locations/europe-west9/indexEndpoints/7497807284316143616"
DEPLOYED_INDEX_ID     = "j2s_deployed_index_oujda"

# ─── Mode test : passer à False pour indexer tous les chunks ─────────────────
TEST_MODE    = False       # False = Indexation complète des chunks manquants
BATCH_SIZE   = 25          # Réduit pour éviter le quota GCP
MAX_RETRIES  = 5           # Nombre de tentatives par batch
RETRY_DELAY  = 30          # Secondes entre deux tentatives (backoff x2)

# ─── Init Vertex AI ──────────────────────────────────────────────────────────
print("Initialisation Vertex AI...")
vertexai.init(project=PROJECT_ID, location=LOCATION)

# ─── Chargement des PDFs ─────────────────────────────────────────────────────
pdf_folder = "pdfs/"
print(f"\n📂 Chargement des PDFs depuis '{pdf_folder}'...")
loader = PyPDFDirectoryLoader(pdf_folder)
docs = loader.load()
print(f"   ✅ {len(docs)} documents PDF chargés")

# ─── Découpage en chunks ─────────────────────────────────────────────────────
print("\n✂️  Découpage en chunks (size=800, overlap=150)...")
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
chunks = splitter.split_documents(docs)
print(f"   ✅ {len(chunks)} chunks créés")

# ─── Mode test : limiter à 50 chunks ─────────────────────────────────────────
if TEST_MODE:
    chunks = chunks[:50]
    print(f"\n⚠️  MODE TEST : on n'indexe que {len(chunks)} chunks.")
    print("   Mets TEST_MODE = False pour indexer la totalité.\n")

# ─── Chargement du tracker de progression (metadata_map.json) ────────────────
import json
metadata_map = {}
if os.path.exists("metadata_map.json"):
    with open("metadata_map.json", "r", encoding="utf-8") as f:
        metadata_map = json.load(f)

# On extrait les contenus déjà indexés pour éviter les doublons
indexed_contents = {m.get("content", "").strip() for m in metadata_map.values()}
print(f"📊 {len(indexed_contents)} chunks déjà reconnus dans la map.")

# ─── Filtrage des chunks à indexer ───────────────────────────────────────────
new_chunks = []
for i, chunk in enumerate(chunks):
    if chunk.page_content.strip() not in indexed_contents:
        # On garde l'ID original pour la cohérence
        chunk.metadata["id"] = f"chunk_{i}"
        new_chunks.append(chunk)

print(f"🆕 {len(new_chunks)} nouveaux chunks à indexer sur {len(chunks)} total.")

if not new_chunks:
    print("✅ Tout est déjà indexé !")
    SystemExit(0)

# On prépare les données pour les nouveaux chunks uniquement
texts     = [chunk.page_content for chunk in new_chunks]
metadatas = [chunk.metadata     for chunk in new_chunks]
ids       = [chunk.metadata["id"] for chunk in new_chunks]

# ─── Chargement des embeddings Jina v3 ───────────────────────────────────────
print("🧠 Chargement du modèle Jina v3...")
embeddings = HuggingFaceEmbeddings(
    model_name="jinaai/jina-embeddings-v3",
    model_kwargs={"device": "cpu", "trust_remote_code": True},
    encode_kwargs={"normalize_embeddings": True},
    cache_folder="./hf_cache_jina_v3",
)

# ─── Connexion à Vertex AI Vector Search ─────────────────────────────────────
print("\n🔗 Connexion à Vertex AI Vector Search...")
vector_store = MatchingEngine.from_components(
    embedding=embeddings,
    project_id=PROJECT_ID,
    region=LOCATION,
    gcs_bucket_name=GCS_BUCKET,
    index_id=INDEX_RESOURCE_NAME,
    endpoint_id=ENDPOINT_RESOURCE_NAME,
)

# ─── Indexation par batches ───────────────────────────────────────────────────
total_batches = (len(texts) - 1) // BATCH_SIZE + 1
print(f"\n📤 Indexation de {len(texts)} nouveaux chunks en {total_batches} batch(s)...\n")

nb_ok = 0
for start in range(0, len(texts), BATCH_SIZE):
    end = start + BATCH_SIZE
    batch_texts = texts[start:end]
    batch_metas = metadatas[start:end]
    batch_ids   = ids[start:end]

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            vector_store.add_texts(texts=batch_texts, metadatas=batch_metas, ids=batch_ids)
            nb_ok += len(batch_texts)
            
            # Mise à jour de la map locale immédiatement pour persister les nouveaux IDs
            for i in range(len(batch_texts)):
                metadata_map[batch_ids[i]] = {
                    "source": batch_metas[i].get("source"),
                    "page": batch_metas[i].get("page"),
                    "content": batch_texts[i],
                    "id": batch_ids[i]
                }
            with open("metadata_map.json", "w", encoding="utf-8") as f:
                json.dump(metadata_map, f, indent=2, ensure_ascii=False)
                
            print(f"✅ Batch {start//BATCH_SIZE + 1}/{total_batches} terminé ({nb_ok} total)")
            break
        except Exception as e:
            print(f"⚠️ Erreur batch {start//BATCH_SIZE + 1} (essai {attempt}): {e}")
            time.sleep(30 * attempt)

    time.sleep(5) # Cooldown quota

# ─── Résumé final ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("✅ INDEXATION TERMINÉE")
print(f"   Chunks indexés avec succès : {nb_ok}")
print(f"   Chunks en erreur           : {nb_error}")
print("=" * 60)
if nb_ok > 0:
    print("\n📊 Vérifie le compteur 'Vectors' dans la console GCP :")
    print("   Vertex AI → Vector Search → ton endpoint → Deployed Index")
    url = (f"https://console.cloud.google.com/vertex-ai/matching-engine/"
           f"index-endpoints/7497807284316143616"
           f"?project={PROJECT_ID}")
    print(f"   {url}")