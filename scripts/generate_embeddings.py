import pandas as pd
import pickle
import os
from sentence_transformers import SentenceTransformer

# --- CONFIGURATION ---
INPUT_FILE = "data/cleaned_dataset.csv"
OUTPUT_FILE = "data/embeddings_data.pkl"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def generate_embeddings():
    print("Démarrage de la vectorisation...")

    # 1. Vérification de l'entrée
    if not os.path.exists(INPUT_FILE):
        print(f" Erreur : Le fichier {INPUT_FILE} n'existe pas.")
        return

    # 2. Chargement des données
    print("Chargement du CSV nettoyé...")
    df = pd.read_csv(INPUT_FILE)

    # Scikit-learn préfère des nombres. On map les sentiments.
    # Si c'est déjà des chiffres, ça ne changera rien.
    label_mapping = {
        "negative": 0, "negative ": 0,
        "neutral": 1, "neutral ": 1,
        "positive": 2, "positive ": 2
    }

    # On applique le mapping seulement si les données sont des chaines de caractères
    if df["airline_sentiment"].dtype == 'object':
        print(" Conversion des labels textuels en numériques...")
        df['label_numeric'] = df["airline_sentiment"].str.lower().str.strip().map(label_mapping)
        # On remplit les valeurs non trouvées (NaN) par 1 (Neutre) par sécurité
        df['label_numeric'] = df['label_numeric'].fillna(1).astype(int)
    else:
        df['label_numeric'] = df["airline_sentiment"].astype(int)

    # Nettoyage des textes vides
    df = df.dropna(subset=['cleaned_text'])
    df = df[df['cleaned_text'].astype(str).str.strip() != ""]

    # 3. Chargement du modèle
    print(f"Chargement du modèle {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    # 4. Génération des embeddings
    print(" Génération des vecteurs en cours...")
    texts = df['cleaned_text'].tolist()
    embeddings = model.encode(texts, show_progress_bar=True)

    # 5. Préparation des données
    data_to_save = {
        "ids": df.index.astype(str).tolist(),
        "texts": texts,
        "labels": df['label_numeric'].tolist(),  # On utilise la version numérique
        "original_labels": df["airline_sentiment"].tolist(),  # On garde l'original pour l'affichage
        "embeddings": embeddings
    }

    # 6. Sauvegarde
    print(f" Sauvegarde dans {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(data_to_save, f)

    print(" Génération terminée avec succès !")
    print(f" Dimensions : {embeddings.shape}")


if __name__ == "__main__":
    generate_embeddings()