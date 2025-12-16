import chromadb
import pickle
import os
import numpy as np
from sklearn.model_selection import train_test_split
from chromadb.config import Settings

# --- CONFIGURATION ---
INPUT_FILE = "data/embeddings_data.pkl"
CHROMA_PATH = "data/chroma_db"
COLLECTION_TRAIN = "aerostream_train"
COLLECTION_TEST = "aerostream_test"


def populate_chromadb():
    print("Démarrage de l'alimentation ChromaDB...")

    # 1. Chargement des données vectorisées
    if not os.path.exists(INPUT_FILE):
        print(f"Erreur : {INPUT_FILE} introuvable. Lancez generate_embeddings.py avant.")
        return

    print(" Chargement du fichier Pickle...")
    with open(INPUT_FILE, "rb") as f:
        data = pickle.load(f)

    ids = data["ids"]
    embeddings = data["embeddings"]
    texts = data["texts"]
    labels = data["labels"]
    original_labels = data["original_labels"]

    print(f"Total des données chargées : {len(ids)} avis.")

    # 2. Split Train / Test (80% / 20%)
    print(" Découpage Train/Test (80/20)...")
    indices = np.arange(len(ids))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42, stratify=labels)

    print(f"   -> Train : {len(train_idx)} avis")
    print(f"   -> Test  : {len(test_idx)} avis")

    # 3. Initialisation de ChromaDB
    print(f"Connexion à ChromaDB (Path: {CHROMA_PATH})...")
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Fonction utilitaire pour ajouter par lots (batch)
    def add_to_collection(collection_name, indices_subset, desc):
        # Création ou récupération de la collection
        try:
            client.delete_collection(name=collection_name)
        except:
            pass

        collection = client.create_collection(metadata={"hnsw:space": "cosine"} , name=collection_name)

        print(f"  Insertion dans '{collection_name}' ({desc})...")

        batch_size = 500
        total = len(indices_subset)

        for i in range(0, total, batch_size):
            batch_idx = indices_subset[i: i + batch_size]

            # Préparation des données pour Chroma
            b_ids = [ids[j] for j in batch_idx]
            b_embeddings = [embeddings[j].tolist() for j in batch_idx]  # Chroma veut des listes Python, pas numpy
            b_docs = [texts[j] for j in batch_idx]

            # Métadonnées : On stocke le Label pour pouvoir l'utiliser plus tard
            b_metadatas = []
            for j in batch_idx:
                b_metadatas.append({
                    "label": int(labels[j]),  # Int (0, 1, 2)
                    "original_label": str(original_labels[j]),  # Str ("negative")
                    "split": desc
                })

            # Insertion
            collection.add(
                ids=b_ids,
                embeddings=b_embeddings,
                metadatas=b_metadatas,
                documents=b_docs
            )
            print(f"      - Batch {i}/{total} ajouté.", end="\r")
        print(f"\n   Collection '{collection_name}' prête.")

    # 4. Insertion des données
    add_to_collection(COLLECTION_TRAIN, train_idx, "TRAIN")
    add_to_collection(COLLECTION_TEST, test_idx, "TEST")

    print("\n Terminé ! Les données sont stockées dans ChromaDB.")
    print(f"Vérifiez le dossier : {os.path.abspath(CHROMA_PATH)}")


if __name__ == "__main__":
    populate_chromadb()