"""
chatbot_j2s.py – Phase 3 (fix LangChain deprecation)
Chatbot RAG interactif en console : Jina v3 + Vertex AI Vector Search + Gemini direct

Utilisation :
    python chatbot_j2s.py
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
TOP_K = 6  # Nombre de chunks à récupérer

# ─── Init ────────────────────────────────────────────────────────────────────
print("🚀 Démarrage du Chatbot RAG (Jina v3 + Vertex AI + Gemini Flash)...")
vertexai.init(project=PROJECT_ID, location=LOCATION)

# ─── Chargement embeddings Jina v3 ───────────────────────────────────────────
print("🧠 Chargement Jina v3 (peut prendre 2-3 min la première fois)...")
embeddings = HuggingFaceEmbeddings(
    model_name="jinaai/jina-embeddings-v3",
    model_kwargs={"device": "cpu", "trust_remote_code": True},
    encode_kwargs={"normalize_embeddings": True},
    cache_folder="./hf_cache_jina_v3",
)
print("   ✅ Embeddings prêts !")

# ─── Connexion à la VectorDB (SDK Direct) ─────────────────────────────────────
from google.cloud.aiplatform.matching_engine.matching_engine_index_endpoint import MatchingEngineIndexEndpoint
print("🔗 Connexion à Vertex AI Vector Search (Direct SDK)...")
try:
    index_endpoint = MatchingEngineIndexEndpoint(ENDPOINT_RESOURCE_NAME)
    print("   ✅ VectorDB connectée !")
except Exception as e:
    print(f"\n❌ Erreur de connexion : {e}")
    raise SystemExit(1)

# ─── LLM Gemini ─────────────────────────────────────────────────────────────
print("💬 Chargement Gemini 2.5 Flash...")
gemini = GenerativeModel("gemini-2.5-flash")

# Chargement table de correspondance métadonnées
import json
import os
metadata_map = {}
if os.path.exists("metadata_map.json"):
    with open("metadata_map.json", "r", encoding="utf-8") as f:
        metadata_map = json.load(f)
print("   ✅ LLM & Métadonnées prêts !")

# ─── Boucle interactive ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("🤖 Chatbot RAG prêt ! (tape 'quitter' pour arrêter)")
print("=" * 60 + "\n")

while True:
    question = input("❓ Ta question : ").strip()

    if question.lower() in {"quitter", "quit", "exit", "q"}:
        print("Au revoir ! 👋")
        break

    if not question:
        continue

    print("\n⏳ Recherche et génération...\n")
    try:
        # 1. Retrieval (SDK Direct) avec RETRY sur DNS
        query_vector = embeddings.embed_query(question)
        
        MAX_RETRIES = 5
        response_vdb = None
        import time
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response_vdb = index_endpoint.find_neighbors(
                    deployed_index_id="j2s_deployed_index_oujda",
                    queries=[query_vector],
                    num_neighbors=TOP_K
                )
                break
            except Exception as e:
                err_str = str(e)
                if "DNS" in err_str or "503" in err_str or "UNAVAILABLE" in err_str:
                    print(f"   ⚠️  Tentative {attempt}/{MAX_RETRIES} - Problème DNS/Réseau. Nouvel essai...")
                    time.sleep(10)
                else:
                    raise e
        
        if not response_vdb:
            print(f"❌ Impossible de joindre la VectorDB après {MAX_RETRIES} tentatives.")
            continue

        # 2. Reconstitution contexte et sources
        context_parts = []
        sources = []
        for neighbor in response_vdb[0]:
            doc_id = str(neighbor.id)
            if doc_id in metadata_map:
                meta = metadata_map[doc_id]
                sources.append(f"{os.path.basename(meta.get('source', '?'))} — p.{meta.get('page', '?')}")
                context_parts.append(meta.get("content", ""))
            else:
                sources.append(f"Inconnu ({doc_id})")
        
        context = "\n\n".join(context_parts)
        sources = list(set(sources))

        # 3. Génération
        prompt = (
            f"Réponds en français à cette question en te basant UNIQUEMENT "
            f"sur les extraits suivants :\n\n{context}\n\n"
            f"Question : {question}\n\nRéponse :"
        )
        response = gemini.generate_content(prompt)

        print("📝 Réponse :")
        print("-" * 50)
        print(response.text)
        print("-" * 50)

        # 4. Sources
        if sources:
            print(f"\n📚 Sources ({len(sources)}) :")
            for s in sources:
                print(f"  • {s}")
        print()

    except Exception as e:
        print(f"❌ Erreur : {e}\n")

    except Exception as e:
        print(f"❌ Erreur : {e}\n")