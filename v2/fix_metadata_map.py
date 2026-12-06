"""
Sauvegarde manuelle du metadata_map.py
Si jamais on ne veut pas relancer l'indexation complète.
"""
import json
import os
import torch
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def generate_map():
    print("⏳ Régénération de la table de métadonnées...")
    # Le dossier est pdfs/ dans v2/
    pdf_folder = "pdfs/"
    if not os.path.exists(pdf_folder):
        print(f"❌ Erreur : Dossier '{pdf_folder}' introuvable.")
        return

    loader = PyPDFDirectoryLoader(pdf_folder)
    documents = loader.load()
    
    # Doit correspondre EXACTEMENT à index_pdfs_with_j2s.py
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    all_chunks = text_splitter.split_documents(documents)
    
    metadata_map = {}
    for i, doc in enumerate(all_chunks):
        # L'ID généré par MatchingEngine dans add_texts est doc.metadata["id"] 
        # si on l'a défini, sinon c'est séquentiel.
        doc_id = f"chunk_{i}"
        metadata_map[doc_id] = {
            "source": doc.metadata.get("source"),
            "page": doc.metadata.get("page"),
            "content": doc.page_content, # Crucial pour le direct SDK
            "id": doc_id
        }
        
    with open("metadata_map.json", "w", encoding="utf-8") as f:
        json.dump(metadata_map, f, ensure_ascii=False, indent=2)
    print(f"✅ metadata_map.json créé ({len(metadata_map)} entrées)")

if __name__ == "__main__":
    generate_map()
