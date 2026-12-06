"""
app_streamlit.py – Phase 4 (fix LangChain deprecation)
Interface Streamlit pour le Chatbot RAG (Jina v3 + Vertex AI + Gemini direct)

Usage :
    streamlit run app_streamlit.py
"""

import streamlit as st
import vertexai
from vertexai.generative_models import GenerativeModel
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import MatchingEngine
import os

# Import du module de reranking
from reranker_utils import get_reranker

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EduAI Chatbot",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS personnalisé ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Fond général */
    .stApp { background-color: #0f1117; color: #e8eaf6; }

    /* Barre latérale */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a237e 0%, #283593 100%);
    }
    section[data-testid="stSidebar"] * { color: #e8eaf6 !important; }

    /* Titre principal */
    .main-title {
        font-family: 'Segoe UI', sans-serif;
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(90deg, #5c6bc0, #42a5f5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #90a4ae;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }

    /* Bulles de chat */
    .chat-user {
        background: #1e3a5f;
        border-radius: 16px 16px 4px 16px;
        padding: 0.8rem 1.2rem;
        margin: 0.5rem 0;
        font-size: 0.95rem;
    }
    .chat-bot {
        background: #1a237e;
        border-left: 3px solid #5c6bc0;
        border-radius: 4px 16px 16px 16px;
        padding: 0.8rem 1.2rem;
        margin: 0.5rem 0;
        font-size: 0.95rem;
    }

    /* Input zone */
    .stChatInput > div { border-color: #3f51b5 !important; background: #1a1a2e !important; }
    .stChatInput textarea { color: #e8eaf6 !important; }

    /* Spinner */
    .stSpinner > div { border-top-color: #5c6bc0 !important; }
    
    /* Styles Premium */
    .stChatMessage { border-radius: 15px; margin-bottom: 10px; }
    .source-tag { 
        display: inline-block; padding: 2px 8px; border-radius: 4px;
        background: #238636; color: white; font-size: 0.8em; margin-right: 5px;
    }
</style>
""", unsafe_allow_html=True)

# ─── Configuration GCP ───────────────────────────────────────────────────────
PROJECT_ID             = "project-2d22b660-2f2d-4069-809"
LOCATION               = "europe-west9"
GCS_BUCKET             = "j2s-rag-oujda-bucket"
INDEX_RESOURCE_NAME    = "projects/535293340504/locations/europe-west9/indexes/4869569873652482048"
ENDPOINT_RESOURCE_NAME = "projects/535293340504/locations/europe-west9/indexEndpoints/7497807284316143616"

# ─── Barre latérale ───────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/parakeet/96/graduation-cap.png", width=80)
    st.title("EduAI Settings")
    
    st.subheader("🌐 Langue / Language")
    lang = st.selectbox("Interface", ["Français 🇫🇷", "English 🇺🇸"])
    is_fr = lang == "Français 🇫🇷"
    
    st.divider()
    
    st.subheader("⚙️ Configuration RAG")
    top_k = st.slider("Chunks finaux (k)", 1, 10, 4)
    use_rerank = st.toggle("🚀 Activer le Reranking", value=True)
    temperature = st.slider("Température Gemini", 0.0, 1.0, 0.3, step=0.1)
    
    st.divider()
    
    st.subheader("📂 Export")
    if "messages" in st.session_state and st.session_state.messages:
        chat_content = "# EduAI Chat Export\n\n"
        for m in st.session_state.messages:
            chat_content += f"## {m['role'].upper()}\n{m['content']}\n\n"
            if m.get("sources"):
                chat_content += f"*Sources: {', '.join(m['sources']) or 'N/A'}*\n\n"
        
        st.download_button(
            label="📄 Télécharger en Markdown",
            data=chat_content,
            file_name="eduai_conversation.md",
            mime="text/markdown"
        )
    
    st.markdown("---")
    st.markdown("### 📊 Infos projet")
    st.info("**VectorDB** : Vertex AI Vector Search\n\n"
            "**Embeddings** : Jina v3 (J2S)\n\n"
            "**LLM** : Gemini 2.5 Flash\n\n"
            "**Chunks** : 845 (size=800)")
    st.markdown("---")
    if st.button("🗑️ Effacer la conversation"):
        st.session_state.messages = []
        st.rerun()

# ─── Titre principal ──────────────────────────────────────────────────────────
main_title = "🎓 EduAI Chatbot" if is_fr else "🎓 EduAI Researcher"
subtitle = "Posez vos questions — je réponds à partir de vos documents PDF" if is_fr else "Ask your questions — I answer from your PDF documents"
st.markdown(f'<div class="main-title">{main_title}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="subtitle">{subtitle}</div>', unsafe_allow_html=True)
st.divider()

# ─── Chargement du pipeline (une seule fois via cache) ────────────────────────
@st.cache_resource(show_spinner=False)
def load_pipeline():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    
    vertexai.init(project=PROJECT_ID, location=LOCATION)

    embeddings = HuggingFaceEmbeddings(
        model_name="jinaai/jina-embeddings-v3",
        model_kwargs={"device": "cpu", "trust_remote_code": True},
        encode_kwargs={"normalize_embeddings": True},
        cache_folder="./hf_cache_jina_v3",
    )

    # Connexion DIRECTE avec le SDK Vertex AI
    from google.cloud.aiplatform.matching_engine.matching_engine_index_endpoint import MatchingEngineIndexEndpoint
    index_endpoint = MatchingEngineIndexEndpoint(ENDPOINT_RESOURCE_NAME)
    
    gemini = GenerativeModel("gemini-2.5-flash")
    
    # Chargement de la table de correspondance métadonnées
    import json
    metadata_map = {}
    if os.path.exists("metadata_map.json"):
        with open("metadata_map.json", "r", encoding="utf-8") as f:
            metadata_map = json.load(f)
            
    return index_endpoint, embeddings, gemini, metadata_map


with st.spinner("⏳ Chargement du modèle et connexion à la VectorDB (1-2 min la première fois)..."):
    try:
        index_endpoint, embeddings, gemini, metadata_map = load_pipeline()
        st.success("✅ Pipeline RAG prêt !", icon="🚀")
    except Exception as e:
        st.error(f"❌ Erreur de chargement : {e}")
        st.warning("Assure-toi d'avoir lancé `gcloud auth application-default login` "
                   "et que l'indexation est terminée (`python index_pdfs_with_j2s.py`).")
        st.stop()

# ─── Historique des messages ──────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.messages.append({
        "role": "assistant",
        "content": "Bonjour ! 👋 Je suis votre assistant basé sur vos PDFs. Posez-moi une question !" if is_fr else "Hello! 👋 I am your assistant based on your PDFs. Ask me a question!",
        "sources": [],
    })

# Affichage de l'historique
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="👤" if message["role"]=="user" else "🤖"):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("📚 Sources"):
                for src in message["sources"]:
                    st.markdown(f"- {src}")

# ─── Zone de saisie ──────────────────────────────────────────────────────────
placeholder = "Posez votre question ici..." if is_fr else "Ask your question here..."
if question := st.chat_input(placeholder):
    # Afficher la question
    st.session_state.messages.append({"role": "user", "content": question, "sources": []})
    with st.chat_message("user", avatar="👤"):
        st.markdown(question)

    # Génération de la réponse
    with st.chat_message("assistant", avatar="🤖"):
        status_text = "🔍 Recherche dans les PDFs..." if is_fr else "🔍 Searching through PDFs..."
        with st.spinner(status_text):
            try:
                # 1. Retrieval (SDK direct)
                query_vector = embeddings.embed_query(question)
                
                # On récupère plus de chunks si on veut reranker (ex: 12)
                initial_k = top_k * 3 if use_rerank else top_k
                
                MAX_RETRIES = 5
                response_vdb = None
                import time
                for attempt in range(1, MAX_RETRIES + 1):
                    try:
                        response_vdb = index_endpoint.find_neighbors(
                            deployed_index_id="j2s_deployed_index_oujda",
                            queries=[query_vector],
                            num_neighbors=initial_k
                        )
                        break
                    except Exception as e:
                        err_str = str(e)
                        if "DNS" in err_str or "503" in err_str or "UNAVAILABLE" in err_str:
                            time.sleep(10)
                        else:
                            raise e
                
                if not response_vdb:
                    err_msg = "❌ Impossible de joindre la VectorDB." if is_fr else "❌ Unable to reach VectorDB."
                    st.error(f"{err_msg} ({attempt} retries)")
                    st.stop()

                # 2. Reconstitution initiale des chunks
                candidate_chunks = []
                for neighbor in response_vdb[0]:
                    doc_id = str(neighbor.id)
                    if doc_id in metadata_map:
                        meta = metadata_map[doc_id]
                        candidate_chunks.append({
                            "content": meta.get("content", ""),
                            "source_label": f"{os.path.basename(meta.get('source', '?'))} — p.{meta.get('page', '?')}"
                        })

                # 3. Reranking Optionnel
                final_chunks = []
                if use_rerank and candidate_chunks:
                    with st.spinner("🧠 Re-classement des résultats..." if is_fr else "🧠 Re-ranking results..."):
                        reranker = get_reranker()
                        raw_contexts = [c["content"] for c in candidate_chunks]
                        reranked_results = reranker.rerank(question, raw_contexts, top_n=top_k)
                        
                        for res in reranked_results:
                            original = candidate_chunks[res["index"]]
                            final_chunks.append({
                                "content": original["content"],
                                "label": f"{original['source_label']} (Score: {res['score']:.2f})"
                            })
                else:
                    # Pas de reranking, on prend les premiers
                    for c in candidate_chunks[:top_k]:
                        final_chunks.append({
                            "content": c["content"],
                            "label": c["source_label"]
                        })

                context = "\n\n".join([c["content"] for c in final_chunks])
                sources = [c["label"] for c in final_chunks]

                # 4. Génération directe
                lang_instruction = "Réponds en français" if is_fr else "Answer in English"
                final_prompt = (
                    f"{lang_instruction} à cette question en te basant UNIQUEMENT "
                    f"sur les extraits suivants :\n\n{context}\n\n"
                    f"Question : {question}\n\nRéponse :"
                )

                response = gemini.generate_content(
                    final_prompt,
                    generation_config={"temperature": temperature}
                )
                answer = response.text

                st.markdown(answer)
                if sources:
                    with st.expander(f"📚 Sources utilisées ({len(sources)})"):
                        for src in sources:
                            st.markdown(f"- `{src}`")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })

            except Exception as e:
                err_msg = f"❌ Erreur : {e}"
                st.error(err_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": err_msg,
                    "sources": [],
                })
