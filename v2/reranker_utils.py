"""
reranker_utils.py
Utilitaire pour le reclassement (Reranking) des chunks récupérés.
Utilise un modèle Cross-Encoder pour calculer un score de pertinence précis.
"""

import torch
from sentence_transformers import CrossEncoder

class EduReranker:
    def __init__(self, model_name="BAAI/bge-reranker-v2-m3"):
        """
        Initialise le modèle de reranking.
        Note: Le modèle 'BGE-Reranker' est excellent pour le multilingue (FR/EN).
        """
        print(f"🧠 Chargement du Reranker: {model_name}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(model_name, device=self.device)
        print(f"   ✅ Reranker prêt sur {self.device}")

    def rerank(self, query, contexts, top_n=5):
        """
        Reclasse une liste de contextes par rapport à une requête.
        Retourne les contextes triés avec leurs scores.
        """
        if not contexts:
            return []

        # Construction des paires (requête, passage)
        pairs = [[query, context] for context in contexts]
        
        # Calcul des scores
        scores = self.model.predict(pairs)
        
        # Association et tri
        results = []
        for i in range(len(contexts)):
            results.append({
                "content": contexts[i],
                "score": float(scores[i]),
                "index": i
            })
        
        # Tri par score décroissant
        results.sort(key=lambda x: x["score"], reverse=True)
        
        return results[:top_n]

# Singleton pour éviter de recharger le modèle à chaque appel
_reranker_instance = None

def get_reranker():
    global _reranker_instance
    if _reranker_instance is None:
        _reranker_instance = EduReranker()
    return _reranker_instance
