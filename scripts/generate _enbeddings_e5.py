import pandas as pd
import pickle
import os
from sentence_transformers import SentenceTransformer

# --- CONFIGURATION ---
INPUT_FILE = "data/cleaned_dataset.csv"
OUTPUT_FILE = "data/embeddings_data_e5.pkl"  # Nouveau fichier de sortie
# Modèle E5 Large V2
MODEL_NAME = "intfloat/e5-large-v2"


def generate_embeddings_e5():
    print(f"🚀 Démarrage de la vectorisation avec {MODEL_NAME}...")

    # 1. Vérification de l'entrée
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Erreur : Le fichier {INPUT_FILE} n'existe pas.")
        return

    # 2. Chargement des données
    print("📥 Chargement du CSV nettoyé...")
    df = pd.read_csv(INPUT_FILE)

    # --- Gestion du Label (Copier-Coller de votre version robuste) ---
    target_col = "airline_sentiment"
    if target_col not in df.columns:
        print(f"❌ Erreur : Colonne '{target_col}' introuvable.")
        return

    # Nettoyage des NaN
    df = df.dropna(subset=['cleaned_text', target_col])
    df = df[df['cleaned_text'].astype(str).str.strip() != ""]

    # Conversion Label
    label_mapping = {"negative": 0, "neutral": 1, "positive": 2}
    df['label_numeric'] = df[target_col].str.lower().str.strip().map(label_mapping).fillna(1).astype(int)

    # --- CRITIQUE POUR E5 : AJOUT DU PRÉFIXE "query: " ---
    # E5 a besoin de ce préfixe pour activer sa performance maximale
    print("✨ Ajout du préfixe 'query: ' pour le modèle E5...")
    df['text_for_e5'] = "query: " + df['cleaned_text']

    # 3. Chargement du modèle (Attention : ~1.5 Go de téléchargement)
    print(f"🧠 Chargement du modèle {MODEL_NAME} (Peut être long)...")
    try:
        model = SentenceTransformer(MODEL_NAME)
    except Exception as e:
        print(f"❌ Erreur mémoire ou réseau : {e}")
        print("💡 Conseil : Si votre PC freeze, essayez 'intfloat/e5-small-v2'")
        return

    # 4. Génération des embeddings
    print("⚡ Génération des vecteurs (1024 dimensions)...")
    # batch_size=16 pour éviter d'exploser la RAM sur un 'Large' model
    texts = df['text_for_e5'].tolist()
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=16)

    # 5. Sauvegarde
    data_to_save = {
        "ids": df.index.astype(str).tolist(),
        "texts": df['cleaned_text'].tolist(),  # On garde le texte original sans le préfixe pour l'affichage
        "labels": df['label_numeric'].tolist(),
        "embeddings": embeddings
    }

    print(f"💾 Sauvegarde dans {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(data_to_save, f)

    print("✅ Génération terminée avec succès !")
    print(f"📊 Nouvelles dimensions : {embeddings.shape}")
    # Devrait afficher (N, 1024)


if __name__ == "__main__":
    generate_embeddings_e5()