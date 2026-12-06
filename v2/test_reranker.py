"""
test_reranker.py
Script de test pour valider l'impact du Reranking sur la qualité du RAG.
"""

from reranker_utils import get_reranker

def test_reranker_logic():
    print("🧪 Test du Reranker...")
    reranker = get_reranker()
    
    query = "Qu'est-ce que le MBWA ?"
    
    # Simulation de chunks récupérés par la VectorDB (certains hors-sujets)
    contexts = [
        "Le MBWA (Management By Wandering Around) est une méthode de gestion...",
        "L'éducation inclusive est un concept qui vise à...",
        "Les défis de la transformation numérique incluent la résistance au changement.",
        "Management par la présence : le MBWA permet de créer un dialogue...",
        "Le budget de l'éducation nationale en 2023 est de..."
    ]
    
    print(f"\nRequête : {query}")
    print(f"Nombre de chunks à classer : {len(contexts)}")
    
    results = reranker.rerank(query, contexts, top_n=3)
    
    print("\n🔝 TOP 3 Reranked Results:")
    for i, res in enumerate(results):
        print(f"{i+1}. [Score: {res['score']:.4f}] {res['content'][:60]}...")

    # Vérification que le MBWA est bien en haut
    if "MBWA" in results[0]["content"]:
        print("\n✅ SUCCÈS : Le reranker a correctement identifié les chunks les plus pertinents.")
    else:
        print("\n❌ ÉCHEC : Le reranker n'a pas mis le chunk pertinent en premier.")

if __name__ == "__main__":
    test_reranker_logic()
