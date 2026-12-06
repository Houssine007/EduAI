"""
test_rag_query.py – Phase 3 (v2 - fix LangChain deprecation)
Script de test du pipeline RAG : query → retrieval (MatchingEngine) → réponse (Gemini direct)

Usage :
    python test_rag_query.py
"""

import vertexai
from vertexai.generative_models import GenerativeModel
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import MatchingEngine
import torch

torch.backends.cuda.matmul.allow_tf32 = False

# ─── Configuration GCP ───────────────────────────────────────────────────────
PROJECT_ID             = "project-2d22b660-2f2d-4069-809"
LOCATION               = "europe-west9"
GCS_BUCKET             = "j2s-rag-oujda-bucket"
INDEX_RESOURCE_NAME    = "projects/535293340504/locations/europe-west9/indexes/4869569873652482048"
ENDPOINT_RESOURCE_NAME = "projects/535293340504/locations/europe-west9/indexEndpoints/7497807284316143616"

# ─── Requêtes de test (modifie-les selon tes PDFs) ───────────────────────────
TEST_QUERIES = [
    "C'est quoi un plan de communication ?",
    "Quels sont les principaux concepts de la transition numérique ?",
    "Explique-moi le Two Sum en algorithmique.",
]

# ─── Init ────────────────────────────────────────────────────────────────────
print("=" * 70)
print("🧪 TEST DU PIPELINE RAG COMPLET")
print("=" * 70)
vertexai.init(project=PROJECT_ID, location=LOCATION)

# ─── Embeddings ──────────────────────────────────────────────────────────────
print("\n🧠 Chargement Jina v3...")
embeddings = HuggingFaceEmbeddings(
    model_name="jinaai/jina-embeddings-v3",
    model_kwargs={"device": "cpu", "trust_remote_code": True},
    encode_kwargs={"normalize_embeddings": True},
    cache_folder="./hf_cache_jina_v3",
)
print("   ✅ Embeddings prêts")

# ─── VectorDB ────────────────────────────────────────────────────────────────
print("🔗 Connexion à Vertex AI Vector Search...")
try:
    vector_store = MatchingEngine.from_components(
        embedding=embeddings,
        project_id=PROJECT_ID,
        region=LOCATION,
        gcs_bucket_name=GCS_BUCKET,
        index_id=INDEX_RESOURCE_NAME,
        endpoint_id=ENDPOINT_RESOURCE_NAME,
    )
    print("   ✅ VectorDB connectée")
except Exception as e:
    print(f"\n❌ Impossible de se connecter à la VectorDB : {e}")
    print("   → Lance d'abord l'indexation avec : python index_pdfs_with_j2s.py")
    raise SystemExit(1)

# ─── LLM : Gemini via vertexai directement (pas LangChain) ───────────────────
print("💬 Chargement Gemini 2.5 Flash (vertexai direct)...")
try:
    gemini = GenerativeModel("gemini-2.5-flash")
    # Chargement table de correspondance métadonnées
    import json
    metadata_map = {}
    if os.path.exists("metadata_map.json"):
        with open("metadata_map.json", "r", encoding="utf-8") as f:
            metadata_map = json.load(f)
            
    print("   ✅ LLM prêt\n")
except Exception as e:
    print(f"   ⚠️  gemini-2.5-flash non trouvé, essai gemini-1.5-flash...")
    try:
        gemini = GenerativeModel("gemini-1.5-flash")
        print("   ✅ LLM prêt (gemini-1.5-flash)\n")
    except Exception as e2:
        print(f"❌ Erreur LLM : {e2}")
        raise SystemExit(1)

# ─── Test de chaque requête ───────────────────────────────────────────────────
for i, query in enumerate(TEST_QUERIES, 1):
    print("=" * 70)
    print(f"🔍 TEST {i}/{len(TEST_QUERIES)}")
    print(f"   Question : {query}")
    print("-" * 70)

    # Retrieval
    try:
        docs = vector_store.similarity_search(query, k=4)
        print(f"📚 {len(docs)} chunk(s) récupérés :")
        for j, doc in enumerate(docs, 1):
            doc_id = doc.metadata.get("id")
            if doc_id in metadata_map:
                meta = metadata_map[doc_id]
                src  = os.path.basename(meta.get("source", "?"))
                page = meta.get("page", "?")
            else:
                src  = doc.metadata.get("source", "?")
                page = doc.metadata.get("page", "?")
            
            excerpt = doc.page_content[:200].replace("\n", " ")
            print(f"   [{j}] {src} p.{page} → {excerpt}...")
    except Exception as e:
        print(f"❌ Erreur retrieval : {e}")
        continue

    # Génération avec Gemini (appel direct)
    try:
        context = "\n\n".join([
            f"Extrait {j+1}:\n{d.page_content}" for j, d in enumerate(docs)
        ])
        prompt = (
            f"Réponds en français à cette question en te basant UNIQUEMENT "
            f"sur les extraits suivants :\n\n{context}\n\nQuestion : {query}\n\nRéponse :"
        )
        response = gemini.generate_content(prompt)
        print(f"\n🤖 Réponse Gemini :")
        print("-" * 50)
        print(response.text)
        print("-" * 50)
    except Exception as e:
        print(f"❌ Erreur Gemini : {e}")

    print()

print("=" * 70)
print("✅ Tests terminés.")
print("   Si les chunks récupérés sont pertinents → le RAG fonctionne !")
print("   Lance ensuite : streamlit run app_streamlit.py")
