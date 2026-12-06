import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    roc_curve,
    roc_auc_score,
    make_scorer,
)


def custom_acc_prec(y_true, y_pred):
    """Critère métier : moyenne entre l'accuracy et la précision."""
    return (accuracy_score(y_true, y_pred) + precision_score(y_true, y_pred, zero_division=0)) / 2


acc_prec_scorer = make_scorer(custom_acc_prec)


def evaluate_classifier(clf, X_test, Y_test, name="Modèle", plot_roc=True):
    """Évalue un classifieur entraîné et retourne (accuracy + précision) / 2."""
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(Y_test, y_pred)
    acc = accuracy_score(Y_test, y_pred)
    prec = precision_score(Y_test, y_pred, zero_division=0)
    auc = roc_auc_score(Y_test, y_proba)
    final_score = (acc + prec) / 2

    print(f"=== {name} ===")
    print(f"Matrice de confusion :\n{cm}")
    print(f"Accuracy : {acc:.3f} | Précision : {prec:.3f} | AUC : {auc:.3f} | Score : {final_score:.3f}\n")

    if plot_roc:
        fpr, tpr, _ = roc_curve(Y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

    return final_score


# 1. Fonction d'apprentissage et de test sur données brutes
def run_classifiers_train_test(clfs, X_train, Y_train, X_test, Y_test, plot_roc=True):
    """Entraîne et compare les classifieurs de clfs sur un découpage train/test."""
    if plot_roc:
        plt.figure(figsize=(7, 5))

    best_score = -1
    best_name = None
    best_clf = None

    for name, clf in clfs.items():
        model = clone(clf)
        model.fit(X_train, Y_train)
        score = evaluate_classifier(model, X_test, Y_test, name=name, plot_roc=plot_roc)

        if score > best_score:
            best_score = score
            best_name = name
            best_clf = model

    if plot_roc:
        plt.plot([0, 1], [0, 1], 'k--', label="Aléatoire (AUC = 0.500)")
        plt.xlabel("Taux de Faux Positifs (FPR)")
        plt.ylabel("Taux de Vrais Positifs (TPR)")
        plt.title("Courbes ROC comparatives")
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.show()

    return best_name, best_clf, best_score


# 2. Fonction d'apprentissage et de test sur données normalisées
def run_classifiers_norm(clfs, X_train, Y_train, X_test, Y_test, plot_roc=True):
    """Normalise les données (fit sur train uniquement) puis évalue les classifieurs."""
    scaler = StandardScaler()
    X_train_norm = scaler.fit_transform(X_train)
    X_test_norm = scaler.transform(X_test)

    best_name, best_clf, best_score = run_classifiers_train_test(
        clfs, X_train_norm, Y_train, X_test_norm, Y_test, plot_roc=plot_roc
    )
    return best_name, best_clf, best_score, X_train_norm, X_test_norm


# 3. Fonction d'apprentissage et de test avec ajout des 3 composantes ACP
def run_classifiers_pca(clfs, X_train, Y_train, X_test, Y_test, n_components=3, plot_roc=True):
    """Normalise, ajoute n_components axes ACP (fit sur train) puis évalue les classifieurs."""
    scaler = StandardScaler()
    X_train_norm = scaler.fit_transform(X_train)
    X_test_norm = scaler.transform(X_test)

    pca = PCA(n_components=n_components, random_state=1)
    X_train_pca = pca.fit_transform(X_train_norm)
    X_test_pca = pca.transform(X_test_norm)

    X_train_concat = np.hstack((X_train_norm, X_train_pca))
    X_test_concat = np.hstack((X_test_norm, X_test_pca))

    best_name, best_clf, best_score = run_classifiers_train_test(
        clfs, X_train_concat, Y_train, X_test_concat, Y_test, plot_roc=plot_roc
    )
    return best_name, best_clf, best_score, X_train_concat, X_test_concat


# 4. Fonction de sélection des variables les plus pertinentes
def select_best_features(X_train, Y_train, X_test, Y_test, best_clf, feature_names=None, plot=True):
    """Classe les variables via Random Forest et détermine le sous-ensemble optimal."""
    rf = RandomForestClassifier(n_estimators=1000, random_state=1, n_jobs=-1)
    rf.fit(X_train, Y_train)

    importances = rf.feature_importances_
    std = np.std([tree.feature_importances_ for tree in rf.estimators_], axis=0)
    sorted_idx = np.argsort(importances)[::-1]

    if feature_names is None:
        feature_names = np.array([f"Var_{i}" for i in range(X_train.shape[1])])

    if plot:
        padding = np.arange(X_train.shape[1]) + 0.5
        plt.figure(figsize=(8, 5))
        plt.barh(padding, importances[sorted_idx], xerr=std[sorted_idx], align='center')
        plt.yticks(padding, feature_names[sorted_idx])
        plt.xlabel("Relative Importance")
        plt.title("Variable Importance (Random Forest)")
        plt.gca().invert_yaxis()
        plt.grid(True, axis='x', alpha=0.3)
        plt.tight_layout()
        plt.show()

    n_features = X_train.shape[1]
    scores = np.zeros(n_features)

    for f in range(n_features):
        model = clone(best_clf)
        model.fit(X_train[:, sorted_idx[:f + 1]], Y_train)
        y_pred = model.predict(X_test[:, sorted_idx[:f + 1]])
        scores[f] = np.round(accuracy_score(Y_test, y_pred), 3)

    best_n = int(np.argmax(scores) + 1)

    if plot:
        plt.figure(figsize=(8, 4))
        plt.plot(np.arange(1, n_features + 1), scores, marker='o')
        plt.axvline(best_n, color='r', linestyle='--', label=f"Optimum : {best_n} variables")
        plt.xlabel("Nombre de Variables")
        plt.ylabel("Accuracy")
        plt.title("Évolution de l'accuracy selon le nombre de variables")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

    selected_indices = sorted_idx[:best_n]
    return selected_indices, best_n


# 5. Fonction de recherche des meilleurs hyperparamètres
def tune_hyperparameters(estimator, param_grid, X_train, Y_train, cv=5):
    """Optimise les hyperparamètres via GridSearchCV selon (accuracy + précision) / 2."""
    grid = GridSearchCV(
        estimator=clone(estimator),
        param_grid=param_grid,
        scoring=acc_prec_scorer,
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(X_train, Y_train)
    print(f"Meilleurs paramètres ({type(estimator).__name__}) : {grid.best_params_}")
    return grid.best_estimator_, grid.best_params_


# 6. Fonction de création et sauvegarde du pipeline
def build_and_save_pipeline(
    best_clf,
    selected_indices,
    X_train,
    Y_train,
    use_scaler=True,
    use_pca=False,
    filename="pipeline_train_test.pkl",
):
    """Assemble le Pipeline complet, l'entraîne sur X_train brut et l'exporte en pickle."""
    steps = []

    if use_scaler:
        steps.append(('scaler', StandardScaler()))

    if use_pca:
        from sklearn.pipeline import FeatureUnion
        steps.append(('features_pca', FeatureUnion([
            ('identity', 'passthrough'),
            ('pca', PCA(n_components=3, random_state=1)),
        ])))

    selector = ColumnTransformer(
        transformers=[('select_top', 'passthrough', selected_indices)],
        remainder='drop',
    )
    steps.append(('feature_selection', selector))
    steps.append(('classifier', best_clf))

    pipeline = Pipeline(steps=steps)
    pipeline.fit(X_train, Y_train)

    with open(filename, 'wb') as f:
        pickle.dump(pipeline, f)

    print(f"Pipeline sauvegardé avec succès dans '{filename}'.")
    return pipeline


# 7. Fonction principale d'orchestration (Train/Test Split)
def pipeline_generation_train_test_split(
    X_train,
    Y_train,
    X_test,
    Y_test,
    clfs,
    param_grids,
    feature_names=None,
    filename="pipeline_train_test.pkl",
    plot=False,
):
    """
    Orchestre :
    1) Comparaison Brut vs Normalisé vs Normalisé+ACP
    2) Sélection de la meilleure stratégie et du meilleur modèle
    3) Sélection des variables optimales (Random Forest)
    4) Tuning des hyperparamètres (GridSearchCV)
    5) Construction et sauvegarde du Pipeline en pickle
    """
    print("--- ÉTAPE 1 : Comparaison des stratégies de préparation ---")
    name_raw, clf_raw, score_raw = run_classifiers_train_test(
        clfs, X_train, Y_train, X_test, Y_test, plot_roc=plot
    )
    name_norm, clf_norm, score_norm, X_tr_norm, X_te_norm = run_classifiers_norm(
        clfs, X_train, Y_train, X_test, Y_test, plot_roc=plot
    )
    name_pca, clf_pca, score_pca, X_tr_pca, X_te_pca = run_classifiers_pca(
        clfs, X_train, Y_train, X_test, Y_test, plot_roc=plot
    )

    strategies = {
        'raw': (score_raw, name_raw, clf_raw, X_train, X_test, False, False),
        'norm': (score_norm, name_norm, clf_norm, X_tr_norm, X_te_norm, True, False),
        'pca': (score_pca, name_pca, clf_pca, X_tr_pca, X_te_pca, True, True),
    }

    best_strat_key = max(strategies, key=lambda k: strategies[k][0])
    best_score, best_name, best_clf, X_tr_sel, X_te_sel, use_scaler, use_pca = strategies[best_strat_key]

    print(f"\n==> Stratégie retenue : '{best_strat_key}' | Meilleur modèle : '{best_name}' (Score = {best_score:.3f})")

    print("\n--- ÉTAPE 2 : Sélection des variables les plus pertinentes ---")
    if use_pca and feature_names is not None:
        feat_names_used = np.append(feature_names, ['PCA1', 'PCA2', 'PCA3'])
    else:
        feat_names_used = feature_names

    selected_indices, best_n = select_best_features(
        X_tr_sel, Y_train, X_te_sel, Y_test, best_clf, feature_names=feat_names_used, plot=plot
    )
    print(f"Nombre optimal de variables retenues : {best_n}")

    print("\n--- ÉTAPE 3 : Optimisation des hyperparamètres (GridSearchCV) ---")
    if best_name in param_grids:
        tuned_clf, _ = tune_hyperparameters(
            best_clf,
            param_grids[best_name],
            X_tr_sel[:, selected_indices],
            Y_train,
            cv=5,
        )
    else:
        tuned_clf = clone(best_clf)

    print("\n--- ÉTAPE 4 : Génération et sauvegarde du Pipeline final ---")
    pipeline = build_and_save_pipeline(
        tuned_clf,
        selected_indices,
        X_train,
        Y_train,
        use_scaler=use_scaler,
        use_pca=use_pca,
        filename=filename,
    )
    return pipeline

import time
from sklearn.model_selection import KFold, cross_val_score


# 8. Fonction de comparaison par 10-fold cross-validation (Partie I.9 & Partie II)
def run_classifiers_cv(clfs, X, Y):
    """
    Évalue chaque classifieur de clfs sur (X, Y) par validation croisée 10-fold.
    Affiche moyenne +/- écart-type pour Accuracy, AUC, (Accuracy+Précision)/2 et le temps.
    Retourne le nom et l'objet du meilleur modèle selon (Accuracy + Précision)/2.
    """
    kf = KFold(n_splits=10, shuffle=True, random_state=0)
    best_score = -1
    best_name = None
    best_clf = None

    for name, clf in clfs.items():
        start_time = time.time()

        cv_acc = cross_val_score(clf, X, Y, cv=kf, scoring='accuracy', n_jobs=-1)
        cv_auc = cross_val_score(clf, X, Y, cv=kf, scoring='roc_auc', n_jobs=-1)
        cv_custom = cross_val_score(clf, X, Y, cv=kf, scoring=acc_prec_scorer, n_jobs=-1)

        elapsed = time.time() - start_time
        mean_custom = np.mean(cv_custom)

        print(f"=== {name} (Temps : {elapsed:.2f}s) ===")
        print(f"  Accuracy               : {np.mean(cv_acc):.3f} +/- {np.std(cv_acc):.3f}")
        print(f"  AUC                    : {np.mean(cv_auc):.3f} +/- {np.std(cv_auc):.3f}")
        print(f"  (Accuracy+Précision)/2 : {mean_custom:.3f} +/- {np.std(cv_custom):.3f}\n")

        if mean_custom > best_score:
            best_score = mean_custom
            best_name = name
            best_clf = clf

    print(f"--> Meilleur modèle (CV) : {best_name} avec un score de {best_score:.3f}\n")
    return best_name, best_clf, best_score


# 9. Sélection des variables optimales en validation croisée
def select_best_features_cv(X, Y, best_clf, feature_names=None, plot=True):
    """Classe les variables via Random Forest et sélectionne le sous-ensemble optimal en 10-fold CV."""
    rf = RandomForestClassifier(n_estimators=1000, random_state=1, n_jobs=-1)
    rf.fit(X, Y)

    importances = rf.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]

    if feature_names is None:
        feature_names = np.array([f"Var_{i}" for i in range(X.shape[1])])

    kf = KFold(n_splits=10, shuffle=True, random_state=0)
    n_features = X.shape[1]
    scores = np.zeros(n_features)

    for f in range(n_features):
        cv_scores = cross_val_score(
            clone(best_clf), X[:, sorted_idx[:f + 1]], Y, cv=kf, scoring=acc_prec_scorer, n_jobs=-1
        )
        scores[f] = np.round(np.mean(cv_scores), 3)

    best_n = int(np.argmax(scores) + 1)

    if plot:
        plt.figure(figsize=(8, 4))
        plt.plot(np.arange(1, n_features + 1), scores, marker='o')
        plt.axvline(best_n, color='r', linestyle='--', label=f"Optimum : {best_n} variables")
        plt.xlabel("Nombre de Variables")
        plt.ylabel("Score CV (Accuracy + Précision)/2")
        plt.title("Sélection de variables en 10-fold CV")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

    return sorted_idx[:best_n], best_n


# 10. Fonction principale d'orchestration en validation croisée (Partie I.9)
def pipeline_generation_cv(
    X,
    Y,
    clfs,
    param_grids,
    feature_names=None,
    filename="pipeline_cv.pkl",
    plot=False,
):
    """
    Orchestre en 10-fold CV :
    1) Comparaison sur données originales, normalisées et normalisées + ACP
    2) Sélection du meilleur modèle et de la meilleure préparation
    3) Sélection des variables pertinentes en CV
    4) Optimisation des hyperparamètres via GridSearchCV
    5) Construction et sauvegarde du Pipeline final dans un fichier pickle
    """
    print("=== 1. Évaluation sur données ORIGINALES ===")
    name_raw, clf_raw, score_raw = run_classifiers_cv(clfs, X, Y)

    print("=== 2. Évaluation sur données NORMALISÉES ===")
    X_norm = StandardScaler().fit_transform(X)
    name_norm, clf_norm, score_norm = run_classifiers_cv(clfs, X_norm, Y)

    print("=== 3. Évaluation sur données NORMALISÉES + 3 ACP ===")
    X_pca_cols = PCA(n_components=3, random_state=1).fit_transform(X_norm)
    X_concat = np.hstack((X_norm, X_pca_cols))
    name_pca, clf_pca, score_pca = run_classifiers_cv(clfs, X_concat, Y)

    strategies = {
        'raw': (score_raw, name_raw, clf_raw, X, False, False),
        'norm': (score_norm, name_norm, clf_norm, X_norm, True, False),
        'pca': (score_pca, name_pca, clf_pca, X_concat, True, True),
    }

    best_strat = max(strategies, key=lambda k: strategies[k][0])
    best_score, best_name, best_clf, X_selected_prep, use_scaler, use_pca = strategies[best_strat]

    print(f"==> Stratégie CV retenue : '{best_strat}' | Meilleur modèle : '{best_name}' (Score = {best_score:.3f})")

    print("\n--- Sélection des variables pertinentes (CV) ---")
    selected_indices, best_n = select_best_features_cv(
        X_selected_prep, Y, best_clf, feature_names=feature_names, plot=plot
    )
    print(f"Nombre optimal de variables retenues : {best_n}")

    print("\n--- Optimisation des hyperparamètres (GridSearchCV) ---")
    if best_name in param_grids:
        tuned_clf, _ = tune_hyperparameters(
            best_clf,
            param_grids[best_name],
            X_selected_prep[:, selected_indices],
            Y,
            cv=10,
        )
    else:
        tuned_clf = clone(best_clf)

    print("\n--- Création et sauvegarde du Pipeline final (CV) ---")
    pipeline = build_and_save_pipeline(
        tuned_clf,
        selected_indices,
        X,
        Y,
        use_scaler=use_scaler,
        use_pca=use_pca,
        filename=filename,
    )
    return pipeline
