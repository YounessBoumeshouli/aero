import re
import string
import pandas as pd
import nltk
from nltk.corpus import stopwords
from datasets import load_dataset


try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

STOPWORDS = set(stopwords.words('english'))


def clean_text(text):

    # 0. Gestion des valeurs vides (Robustesse)
    if not isinstance(text, str):
        return ""

    # 1. Conversion en minuscules
    text = text.lower()

    # 2. Suppression des URLs (http, https, www)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # 3. Suppression des balises HTML éventuelles
    text = re.sub(r'<.*?>', '', text)

    # 4. Suppression des mentions (@VirginAmerica, @United...)
    text = re.sub(r'@\w+', '', text)

    # 5. Suppression de la ponctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # 6. Suppression des nombres (souvent inutiles pour le sentiment)
    text = re.sub(r'\d+', '', text)

    # 7. Tokenization et Suppression des Stop-words
    words = text.split()
    cleaned_words = [w for w in words if w not in STOPWORDS and len(w) > 2]  # on garde mots > 2 lettres

    return " ".join(cleaned_words)


def run_cleaning_pipeline():
    print("🧹 Démarrage du pipeline de nettoyage...")

    sample_tweets = [
        "I love flying @VirginAmerica! Best service ever. http://virgin.com",
        "WORST experience... delay was 3 hours :( #angry",
        "Ticket cost $300? Are you kidding me?? @United",
        None,
        "Just landed."
    ]

    print("\n--- 🧪 Test Unitaire ---")
    for tweet in sample_tweets:
        cleaned = clean_text(tweet)
        print(f"Original : {tweet}")
        print(f"Nettoyé  : {cleaned}")
        print("-" * 20)

    print("\n📦 Chargement du dataset US Airlines...")
    dataset = load_dataset("7Xan7der7/us_airline_sentiment", split="train")
    df = dataset.to_pandas()



    print(f"Traitement de {len(df)} lignes... (Cela peut prendre quelques secondes)")


    col_name = 'text' if 'text' in df.columns else df.columns[0]

    df['cleaned_text'] = df[col_name].apply(clean_text)

    print("\n--- 📊 Aperçu des résultats ---")
    print(df[[col_name, 'cleaned_text']].head())

    output_file = "data/cleaned_dataset.csv"
    df.to_csv(output_file, index=False)
    print(f"\n✅ Fichier nettoyé sauvegardé sous : {output_file}")


if __name__ == "__main__":
    run_cleaning_pipeline()