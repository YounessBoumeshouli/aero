import pickle
import os
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC  # On peut utiliser le SVC non-linéaire ici
from sklearn.metrics import classification_report

# --- CONFIGURATION ---
# Mettez ici le fichier E5 ou MiniLM
INPUT_FILE = "data/embeddings_data_e5.pkl"
# INPUT_FILE = "data/embeddings_data.pkl"

OUTPUT_FILE = "data/best_embedding_model.pkl"


def optimize_embeddings():
    print(f"🚀 Optimisation du modèle sur les embeddings : {INPUT_FILE}")

    if not os.path.exists(INPUT_FILE):
        return print(f"❌ {INPUT_FILE} introuvable.")

    # 1. Chargement des vecteurs pré-calculés
    with open(INPUT_FILE, "rb") as f:
        data = pickle.load(f)

    X = data["embeddings"]
    y = data["labels"]

    # 2. Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 3. Définition des modèles à tester
    # Note: Pas de Pipeline ici car X est déjà vectorisé !
    estimator = LogisticRegression()  # Placeholder

    param_grid = [
        # Logistic Regression
        {
            'estimator': [LogisticRegression(max_iter=1000, class_weight='balanced')],
            'estimator__C': [0.1, 1, 10, 100],
            'estimator__solver': ['lbfgs', 'liblinear']
        },
        # SVM (Ici on peut tester le noyau RBF car les embeddings sont denses)
        {
            'estimator': [SVC(class_weight='balanced')],
            'estimator__C': [0.1, 1, 10],
            'estimator__kernel': ['linear', 'rbf']  # RBF marche parfois mieux sur les embeddings
        }
    ]

    # Pour contourner une limitation technique de GridSearchCV avec une liste d'estimateurs directs,
    # on utilise souvent une classe wrapper, mais ici, pour faire simple,
    # nous allons faire deux GridSearch séparés ou utiliser une boucle simple.

    # Version simplifiée et robuste : Optimiser le SVM (souvent le meilleur sur embeddings)
    print("🧠 Optimisation du SVM sur Embeddings...")

    params = {
        'C': [0.1, 1, 10],
        'kernel': ['linear', 'rbf'],
        'gamma': ['scale', 'auto']
    }

    svc = SVC(class_weight='balanced')

    grid = GridSearchCV(svc, params, cv=3, scoring='f1_macro', verbose=1, n_jobs=-1)
    grid.fit(X_train, y_train)

    # 4. Résultats
    print(f"🏆 Meilleur Score (SVM) : {grid.best_score_:.4f}")
    print(f"⚙️ Meilleurs params : {grid.best_params_}")

    # 5. Validation
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    print("\n📊 Rapport Final (Embeddings Optimized):")
    print(classification_report(y_test, y_pred, target_names=["Negative", "Neutral", "Positive"]))

    # 6. Sauvegarde
    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(best_model, f)
    print(f"💾 Sauvegardé dans {OUTPUT_FILE}")


if __name__ == "__main__":
    optimize_embeddings()