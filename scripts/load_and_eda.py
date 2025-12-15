import os
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset

# Configuration
DATASET_NAME = "7Xan7der7/us_airline_sentiment"
OUTPUT_DIR = "data"  # Dossier où sauvegarder les graphiques
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_and_analyze():
    print(f"📥 Chargement du dataset : {DATASET_NAME}...")

    # 1. Chargement depuis Hugging Face
    try:
        dataset = load_dataset(DATASET_NAME, split="train")
        df = dataset.to_pandas()
        print(" Dataset chargé avec succès.")
        print(f" Dimensions du dataset : {df.shape}")
        print("-" * 30)
        print("Aperçu des données :")
        print(df.head())
        print("-" * 30)
    except Exception as e:
        print(f" Erreur lors du chargement : {e}")
        return

    # Vérification des noms de colonnes (Adaptation si nécessaire)
    # Généralement : 'text' pour l'avis et 'label' pour le sentiment
    text_col = 'text' if 'text' in df.columns else df.columns[0]
    label_col = 'label' if 'label' in df.columns else df.columns[1]

    # --- 2. Analyse de la distribution des classes ---
    print("\n Analyse de la distribution des classes (Sentiments)...")
    class_counts = df[label_col].value_counts()
    class_percentages = df[label_col].value_counts(normalize=True) * 100

    print(class_counts)
    print("\nPourcentages :")
    print(class_percentages)

    # Visualisation : Diagramme en bâtons (Bar Chart)
    plt.figure(figsize=(8, 5))
    class_counts.plot(kind='bar', color=['#ff9999', '#66b3ff', '#99ff99'])
    plt.title('Distribution des Sentiments (Classes)')
    plt.xlabel('Label (0=Neg, 1=Neu, 2=Pos généralement)')
    plt.ylabel('Nombre d\'avis')
    plt.xticks(rotation=0)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # Sauvegarde
    save_path_class = os.path.join(OUTPUT_DIR, "eda_class_distribution.png")
    plt.savefig(save_path_class)
    print(f" Graphique sauvegardé : {save_path_class}")
    plt.close()

    # --- 3. Analyse des longueurs de texte ---
    print("\n Analyse de la longueur des textes...")
    df['text_length'] = df[text_col].astype(str).apply(len)

    stats = df['text_length'].describe()
    print(stats)

    plt.figure(figsize=(10, 6))
    plt.hist(df['text_length'], bins=50, color='skyblue', edgecolor='black')
    plt.title('Distribution de la longueur des avis (Caractères)')
    plt.xlabel('Longueur du texte')
    plt.ylabel('Fréquence')
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    plt.axvline(stats['mean'], color='red', linestyle='dashed', linewidth=1, label=f"Moyenne: {stats['mean']:.2f}")
    plt.legend()

    save_path_len = os.path.join(OUTPUT_DIR, "eda_text_length.png")
    plt.savefig(save_path_len)
    print(f"Graphique sauvegardé : {save_path_len}")
    plt.close()

    print("\n Analyse terminée.")


if __name__ == "__main__":
    load_and_analyze()