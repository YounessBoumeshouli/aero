import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --- CONFIGURATION ---
INPUT_FILE = "data/embeddings_data_e5.pkl"
MODEL_OUTPUT_FILE = "data/sentiment_model_e5.pkl"
REPORT_TEXT_FILE = "data/full_model_report_e5.txt"  # Nouveau fichier rapport
METRICS_IMAGE = "data/all_models_confusion_matrices_e5.png"  # Nouvelle image comparative


def train_and_evaluate_all():
    print("🚀 Démarrage de l'évaluation comparative complète...")

    if not os.path.exists(INPUT_FILE):
        print(f"❌ Erreur : {INPUT_FILE} introuvable.")
        return

    print("📥 Chargement des embeddings...")
    with open(INPUT_FILE, "rb") as f:
        data = pickle.load(f)

    X = data["embeddings"]
    y = data["labels"]

    # Mapping
    labels_names = ["Negative", "Neutral", "Positive"]

    print("✂️ Découpage Train/Test (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Définition des modèles (Tous équilibrés)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
        "SVM (Linear)": SVC(kernel='linear', random_state=42, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced")
    }

    # Variables pour stocker le meilleur modèle
    best_acc = 0
    best_model_name = ""
    best_model_obj = None

    # Préparation de la figure pour les matrices (2 lignes, 2 colonnes)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()  # Aplatir pour itérer facilement

    # Ouverture du fichier texte pour écrire le rapport
    with open(REPORT_TEXT_FILE, "w", encoding="utf-8") as f_report:
        f_report.write("📊 RAPPORT DÉTAILLÉ DES PERFORMANCES - AEROSTREAM\n")
        f_report.write("=" * 60 + "\n\n")

        print("\n🥊 Début du combat des algorithmes :")

        for idx, (name, model) in enumerate(models.items()):
            print(f"⏳ Entraînement de : {name}...", end=" ")

            # Train
            model.fit(X_train, y_train)

            # Predict
            y_pred = model.predict(X_test)

            # Metrics
            acc = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, target_names=labels_names)
            cm = confusion_matrix(y_test, y_pred)

            print(f"-> Accuracy : {acc:.4f}")

            # Écriture dans le fichier rapport
            f_report.write(f"MODEL: {name}\n")
            f_report.write(f"ACCURACY: {acc:.4f}\n")
            f_report.write("-" * 30 + "\n")
            f_report.write(report)
            f_report.write("\n" + "=" * 60 + "\n\n")

            # Dessin de la matrice de confusion
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                        xticklabels=["Neg", "Neu", "Pos"],
                        yticklabels=["Neg", "Neu", "Pos"])
            axes[idx].set_title(f"{name} (Acc: {acc:.2%})")
            axes[idx].set_ylabel('Vrai Label')
            axes[idx].set_xlabel('Prédiction')

            # Sauvegarde du meilleur
            if acc > best_acc:
                best_acc = acc
                best_model_name = name
                best_model_obj = model

    # Sauvegarde de l'image comparative
    plt.tight_layout()
    plt.savefig(METRICS_IMAGE)
    print(f"\n📈 Comparatif visuel sauvegardé : {METRICS_IMAGE}")
    print(f"📄 Rapport textuel complet : {REPORT_TEXT_FILE}")

    # Sauvegarde du modèle final
    print(f"🏆 LE GAGNANT EST : {best_model_name} ({best_acc:.2%})")
    print(f"💾 Sauvegarde du modèle dans {MODEL_OUTPUT_FILE}...")
    with open(MODEL_OUTPUT_FILE, "wb") as f:
        pickle.dump(best_model_obj, f)

    print("✅ Terminé.")


if __name__ == "__main__":
    train_and_evaluate_all()