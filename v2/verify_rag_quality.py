"""
verify_rag_quality.py – Phase 1 Validation
Évaluation de la qualité des réponses (Pertinence des sources, Hallucinations)

Usage :
    python verify_rag_quality.py
"""

import vertexai
from vertexai.generative_models import GenerativeModel
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import MatchingEngine
import os

# ─── Configuration GCP ───────────────────────────────────────────────────────
PROJECT_ID             = "project-2d22b660-2f2d-4069-809"
LOCATION               = "europe-west9"
GCS_BUCKET             = "j2s-rag-oujda-bucket"
INDEX_RESOURCE_NAME    = "projects/535293340504/locations/europe-west9/indexes/4869569873652482048"
ENDPOINT_RESOURCE_NAME = "projects/535293340504/locations/europe-west9/indexEndpoints/7497807284316143616"

# Questions de test pour vérifier la qualité (adapté à tes PDFs)
TEST_QUESTIONS = [
    "Qu'est-ce que l'éducation inclusive d'après les documents ?",
    "Quels sont les défis majeurs mentionnés dans les rapports ?",
    "Explique moi un concept technique trouvé dans les PDFs.",
    "Qui est l'auteur principal de ces documents si mentionné ?",
]

def main():
    print("======================================================================")
    print("🔍 VÉRIFICATION DE LA QUALITÉ DU RAG (Phase 1)")
    print("======================================================================\n")

    # 1. Initialisation
    vertexai.init(project=PROJECT_ID, location=LOCATION)
    
    print("🧠 Chargement Jina v3...")
    embeddings = HuggingFaceEmbeddings(
        model_name="jinaai/jina-embeddings-v3",
        model_kwargs={"device": "cpu", "trust_remote_code": True},
        encode_kwargs={"normalize_embeddings": True},
        cache_folder="./hf_cache_jina_v3",
    )

    # 2. VectorDB (Connexion DIRECTE avec le SDK Vertex AI pour éviter le bug DNS LangChain)
    from google.cloud.aiplatform.matching_engine.matching_engine_index_endpoint import MatchingEngineIndexEndpoint
    print(f"📡 Connexion directe à l'endpoint : {ENDPOINT_RESOURCE_NAME}...")
    my_index_endpoint = MatchingEngineIndexEndpoint(ENDPOINT_RESOURCE_NAME)
    DEPLOYED_INDEX_ID = "j2s_deployed_index_oujda" # ID trouvé lors du diagnostic

    print("💬 Chargement Gemini 2.5 Flash...")
    gemini = GenerativeModel("gemini-2.5-flash")
    print("✅ Pipeline prêt\n")

    # Chargement de la table de correspondance métadonnées
    import json
    metadata_map = {}
    if os.path.exists("metadata_map.json"):
        with open("metadata_map.json", "r", encoding="utf-8") as f:
            metadata_map = json.load(f)

    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"--- TEST {i} : {question} ---")
        
        # A. Retrieval (Vecteur d'abord) avec RETRY sur DNS
        query_vector = embeddings.embed_query(question)
        
        MAX_RETRIES = 5
        response = None
        import time
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = my_index_endpoint.find_neighbors(
                    deployed_index_id=DEPLOYED_INDEX_ID,
                    queries=[query_vector],
                    num_neighbors=4
                )
                break
            except Exception as e:
                err_str = str(e)
                if "DNS" in err_str or "503" in err_str or "UNAVAILABLE" in err_str:
                    print(f"   ⚠️  Tentative {attempt}/{MAX_RETRIES} - Erreur de connexion (DNS/Réseau). Nouvel essai dans 10s...")
                    time.sleep(10)
                else:
                    print(f"   ❌ Erreur critique : {e}")
                    break
        
        if not response:
            print(f"   SKIPPING TEST {i} (VectorDB injoignable après {MAX_RETRIES} essais)\n")
            continue
            
        # B. Récupération des chunks et métadonnées
        context_parts = []
        real_sources  = []
        
        for neighbor in response[0]:
            doc_id = str(neighbor.id) # Force string
            print(f"   [Debug] ID trouvé : '{doc_id}'") # DEBUG
            if doc_id in metadata_map:
                meta = metadata_map[doc_id]
                real_sources.append(f"{os.path.basename(meta.get('source', '?'))} p.{meta.get('page', '?')}")
                context_parts.append(meta.get("content", ""))
            else:
                real_sources.append(f"ID_INCONNU({doc_id})")

        # C. Construction du prompt
        context = "\n\n".join([f"Extrait {idx+1}:\n{text}" for idx, text in enumerate(context_parts)])
        prompt = (
            f"Réponds en français à cette question en te basant UNIQUEMENT "
            f"sur les extraits suivants. Si la réponse n'est pas dans le contexte, "
            f"dis franchement 'Information non trouvée'.\n\n"
            f"CONTEXTE :\n{context}\n\n"
            f"QUESTION : {question}\n\n"
            f"RÉPONSE :"
        )

        # D. Génération
        response_content = gemini.generate_content(prompt)
        answer = response_content.text

        # E. Évaluation qualitative
        eval_prompt = (
            f"En tant qu'évaluateur, regarde la réponse suivante et dis-moi si elle est "
            f"bien supportée par le contexte fourni. Réponds par 'FIDÈLE' ou 'HALLUCINATION'.\n\n"
            f"CONTEXTE :\n{context}\n\n"
            f"RÉPONSE À ÉVALUER :\n{answer}\n\n"
            f"ÉVALUATION :"
        )
        eval_res = gemini.generate_content(eval_prompt).text.strip()

        # F. Affichage
        print(f"📄 Sources : {list(set(real_sources))}")
        print(f"🤖 Réponse : {answer[:200]}...")
        print(f"⚖️ Verdict : {eval_res}\n")

    print("======================================================================")
    print("✅ Vérification terminée")
    print("======================================================================")

if __name__ == "__main__":
    main()
