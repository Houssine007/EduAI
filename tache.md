# RAG Project - Roadmap & Prochaines Étapes

**Date :** 17 mars 2026  
**Objectif :** Valider le prototype puis faire évoluer le système vers une version plus complète et proche du document du collègue.

---

## État Actuel

- VectorDB (Vertex AI Vector Search) créée et déployée (statut **Prêt**)
- 318 PDFs chargés → 845 chunks créés
- Modèle **Jina Embeddings v3 (J2S)** chargé avec succès
- 50 chunks déjà indexés dans la VectorDB (grâce à ton ami)
- Interface Streamlit créée

**Prochain objectif prioritaire :** Valider le prototype complet avec les 50 chunks avant d’indexer le reste.

---

## Roadmap des Prochaines Étapes

### Phase 1 : Validation du Prototype (TERMINÉE ✅)
**Objectif :** Vérifier que toute la chaîne RAG fonctionne avec les sources et la qualité attendue.

**Résultats :**
- [x] Script `test_rag_query.py` et `verify_rag_quality.py` fonctionnels.
- [x] Sources affichées précisément (PDF + Page) malgré les UUIDs.
- [x] Interface Streamlit bilingue avec export Markdown.
- [x] Résilience DNS (5 retries) implémentée.

---

### Phase 2 : Améliorations & Évolution (EN COURS 🚀)

**Objectif :** Étendre la base de connaissances et affiner l'expérience.

**Tâches :**
1. **Indexer le reste des chunks (Phase 2.2)**
   - Utiliser `index_pdfs_with_j2s.py` avec le mode "Smart Resume" (déjà prêt).
   - Passer de 425 → 845 chunks.

2. **Améliorer l'interface Streamlit (Phase 2.1 - TERMINÉE ✅)**
   - Design professionnel Dark Mode.
   - Sélecteur de langue FR/EN.
   - Export Markdown des conversations.

3. **Ajouter des fonctionnalités avancées**
   - Reranking des résultats
   - Hybrid Search (si possible)
   - Meilleure gestion du contexte

4. **Se rapprocher de l’architecture du collègue**
   - Pipeline d’ingestion plus automatisé
   - Déploiement sur Cloud Run
   - Observabilité (logs + monitoring)
   - Sécurité IAM renforcée

---

### Phase 3 : Documentation & Présentation Finale

- Rédiger un rapport technique clair
- Comparaison détaillée entre notre implémentation et celle du collègue
- Préparer une démo fonctionnelle pour l’encadrant

---

**Prochaines actions immédiates (à faire aujourd’hui) :**

- Créer et tester le script `test_rag_query.py` avec les 50 chunks
- Valider que le RAG fonctionne correctement
- Améliorer légèrement l’interface Streamlit

---
