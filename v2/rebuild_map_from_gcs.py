"""
rebuild_map_from_gcs.py
Synchronise la table de métadonnées locale avec les UUIDs déjà présents dans GCS.
Évite de devoir refaire l'indexation (upsert) qui est trop lente.
"""

import os
import json
from google.cloud import storage
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Config
GCS_BUCKET = "j2s-rag-oujda-bucket"
PDF_FOLDER = "pdfs/"
METADATA_MAP_FILE = "metadata_map.json"

def main():
    print("🚀 Reconstruction de la map à partir de GCS...")
    
    # 1. Charger les chunks locaux (pour faire le matching de texte)
    print(f"📄 Chargement des PDFs locaux depuis '{PDF_FOLDER}'...")
    loader = PyPDFDirectoryLoader(PDF_FOLDER)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    local_chunks = splitter.split_documents(docs)
    print(f"   ✅ {len(local_chunks)} chunks locaux générés.")

    # 2. Lister les fichiers dans GCS
    client = storage.Client()
    bucket = client.bucket(GCS_BUCKET)
    blobs = list(bucket.list_blobs(prefix="documents/"))
    print(f"   📡 {len(blobs)} documents trouvés dans GCS.")

    metadata_map = {}
    
    # 3. Pour chaque blob GCS, trouver le chunk local correspondant par le texte
    from tqdm import tqdm
    for blob in tqdm(blobs, desc="Matching GCS -> Local"):
        uuid = blob.name.replace("documents/", "")
        
        # On télécharge le contenu (texte brut)
        content_gcs = blob.download_as_text(encoding="utf-8").strip()
        
        # On cherche le match parfait ou partiel
        match_found = False
        for chunk in local_chunks:
            # On compare le début du texte pour aller vite
            if chunk.page_content.strip() == content_gcs:
                metadata_map[uuid] = {
                    "source": chunk.metadata.get("source"),
                    "page": chunk.metadata.get("page"),
                    "content": chunk.page_content,
                    "id": uuid
                }
                match_found = True
                break
        
        if not match_found:
            # Essai de matching partiel si whitespace différent
            for chunk in local_chunks:
                if chunk.page_content[:100] in content_gcs[:100]:
                    metadata_map[uuid] = {
                        "source": chunk.metadata.get("source"),
                        "page": chunk.metadata.get("page"),
                        "content": chunk.page_content,
                        "id": uuid
                    }
                    break

    # 4. Sauvegarder
    with open(METADATA_MAP_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata_map, f, indent=2, ensure_ascii=False)
        
    print(f"\n✅ {len(metadata_map)} entrées synchronisées dans {METADATA_MAP_FILE}.")

if __name__ == "__main__":
    main()
