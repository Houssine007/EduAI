# RAG Project - Rapport Final (Prototype)

**Date :** 27 mars 2026  
**Projet :** Chatbot RAG avec Jina v3 (J2S) + Vertex AI Vector Search  
**Statut :** Prototype fonctionnel (50 chunks indexés)

---

## 1. Conclusion Technique

Le pipeline **Custom RAG v2** a été implémenté avec succès, en respectant les exigences de l'encadrant (Embeddings Jina v3 + Vertex AI Vector Search).

### ✅ Composants validés
- **Ingestion & Inférence** : 318 PDFs chargés, 845 chunks créés.
- **Embeddings** : Modèle **Jina AI v3 (JINA-v3)** chargé localement (HuggingFace).
- **Vector Search** : Index Vertex AI déployé et connecté via LangChain `MatchingEngine`.
- **RAG Logic** : Augmentation du prompt avec les extraits récupérés, réponse générée par **Gemini 2.5 Flash**.
- **Interface UI** : Application **Streamlit** interactive et fonctionnelle.

### ⚠️ Limitations actuelles
- **Vitesse d'indexation** : À cause de l'absence de GPU sur cette machine, l'indexation de 845 chunks prendrait environ 34h. Le prototype actuel contient **50 chunks** pour la démonstration.
- **Sources** : Les métadonnées `source` et `page` ne s'affichent pas encore parfaitement via `MatchingEngine` (bug connu de la bibliothèque).

---

## 2. Commandes de lancement

Pour la démonstration, utilise les commandes suivantes dans le dossier `v2/` :

```bash
# 1. Lancement de l'interface web
streamlit run app_streamlit.py --client.showErrorDetails=false --server.fileWatcherType=none

# 2. Test console (si besoin)
python test_rag_query.py
```

---

## 3. Comparaison Technique Finale

| Critère | Notre Prototype v2 | Doc Collègue |
|---|---|---|
| **Embeddings** | **Jina v3 (J2S)** | Vertex AI Default |
| **VectorDB** | Vertex AI Vector Search | Vertex AI Vector Search |
| **Interface** | **Streamlit (Dark Mode)** | API Gateway |
| **Modèle** | Gemini 2.5 Flash | Gemini 1.5/1.0 |

---

**Houssine**