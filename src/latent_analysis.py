"""Latent space visualization (PCA 2D, t-SNE), linear probing, and alignment."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.manifold import TSNE
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def project_2d(
    embeddings: NDArray[np.float64],
    seed: int = 42,
    perplexity: float = 30.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project high-dimensional embeddings into 2D via PCA and t-SNE."""
    X = np.asarray(embeddings, dtype=np.float64)
    pca_2d = PCA(n_components=2, random_state=seed).fit_transform(X)
    tsne_2d = TSNE(
        n_components=2,
        perplexity=min(perplexity, max(5.0, (len(X) - 1) / 3.0)),
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(X)
    return pca_2d, tsne_2d


def probe_continuous(
    embeddings: NDArray[np.float64],
    target: NDArray[np.float64],
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Out-of-fold Ridge regression probing (zero data leakage) -> R^2 mean +- std."""
    valid = ~np.isnan(target)
    X = np.asarray(embeddings[valid], dtype=np.float64)
    y = np.asarray(target[valid], dtype=np.float64)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    alphas = np.logspace(-3, 4, 29)
    scores = []
    for train_idx, val_idx in kf.split(X):
        pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
        pipe.fit(X[train_idx], y[train_idx])
        preds = pipe.predict(X[val_idx])
        scores.append(float(r2_score(y[val_idx], preds)))

    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores, ddof=1)),
        "n_samples": int(len(y)),
    }


def probe_binary(
    embeddings: NDArray[np.float64],
    target: NDArray[np.int_],
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Out-of-fold LogisticRegression probing for binary targets -> ROC-AUC mean +- std."""
    X = np.asarray(embeddings, dtype=np.float64)
    y = np.asarray(target, dtype=np.int64)

    pos_count = int(y.sum())
    neg_count = int(len(y) - pos_count)
    if min(pos_count, neg_count) < n_splits:
        return {"mean": float("nan"), "std": float("nan"), "n_pos": pos_count}

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for train_idx, val_idx in skf.split(X, y):
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, C=1.0, random_state=seed),
        )
        pipe.fit(X[train_idx], y[train_idx])
        probs = pipe.predict_proba(X[val_idx])[:, 1]
        scores.append(float(roc_auc_score(y[val_idx], probs)))

    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores, ddof=1)),
        "n_pos": pos_count,
    }


def probe_multiclass_ovr(
    embeddings: NDArray[np.float64],
    labels: NDArray[Any],
    n_splits: int = 5,
    min_class_count: int = 10,
    seed: int = 42,
) -> dict[str, float]:
    """Out-of-fold One-vs-Rest LogisticRegression probing -> macro ROC-AUC mean +- std."""
    s = pd.Series(labels)
    counts = s.value_counts()
    valid_classes = counts[counts >= min_class_count].index
    mask = s.isin(valid_classes).to_numpy()

    X = np.asarray(embeddings[mask], dtype=np.float64)
    y = s[mask].to_numpy()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for train_idx, val_idx in skf.split(X, y):
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, C=1.0, random_state=seed),
        )
        pipe.fit(X[train_idx], y[train_idx])
        probs = pipe.predict_proba(X[val_idx])
        auc = float(
            roc_auc_score(y[val_idx], probs, multi_class="ovr", average="macro")
        )
        scores.append(auc)

    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores, ddof=1)),
        "n_classes": int(len(valid_classes)),
        "n_samples": int(len(y)),
    }


def run_all_probing(
    user_embeddings_dict: dict[str, NDArray[np.float64]],
    item_embeddings_dict: dict[str, NDArray[np.float64]],
    users_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    train_df: pd.DataFrame,
    genres: list[str],
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run complete supervised linear probing on users and items for all models.

    Returns:
        summary_df: main probing table (user age/gender/occupation; movie year/pop/macro-genre).
        genre_df: detailed ROC-AUC per individual movie genre across models.
    """
    users_sorted = users_df.sort_values("user_id").reset_index(drop=True)
    movies_sorted = movies_df.sort_values("item_id").reset_index(drop=True)

    user_age = users_sorted["age"].to_numpy(dtype=np.float64)
    user_gender = (users_sorted["gender"] == "M").to_numpy(dtype=np.int64)
    user_occ = users_sorted["occupation"].to_numpy()
    user_activity = np.log1p(
        np.bincount(train_df["user_id"].to_numpy(dtype=np.intp), minlength=len(users_sorted))
    )

    movie_year = movies_sorted["year"].to_numpy(dtype=np.float64)
    movie_pop = np.log1p(
        np.bincount(train_df["item_id"].to_numpy(dtype=np.intp), minlength=len(movies_sorted))
    )

    summary_rows: list[dict[str, Any]] = []
    genre_rows: list[dict[str, Any]] = []

    for model_name in user_embeddings_dict:
        Z = user_embeddings_dict[model_name]
        W = item_embeddings_dict[model_name]

        # User probes
        age_res = probe_continuous(Z, user_age, n_splits=n_splits, seed=seed)
        act_res = probe_continuous(Z, user_activity, n_splits=n_splits, seed=seed)
        gen_res = probe_binary(Z, user_gender, n_splits=n_splits, seed=seed)
        occ_res = probe_multiclass_ovr(Z, user_occ, n_splits=n_splits, seed=seed)

        # Movie continuous probes
        year_res = probe_continuous(W, movie_year, n_splits=n_splits, seed=seed)
        pop_res = probe_continuous(W, movie_pop, n_splits=n_splits, seed=seed)

        # Movie 19-genre probes
        valid_genre_aucs = []
        for g in genres:
            y_g = movies_sorted[g].to_numpy(dtype=np.int64)
            res_g = probe_binary(W, y_g, n_splits=n_splits, seed=seed)
            genre_rows.append(
                {
                    "model": model_name,
                    "genre": g,
                    "n_pos": res_g["n_pos"],
                    "roc_auc_mean": res_g["mean"],
                    "roc_auc_std": res_g["std"],
                }
            )
            if not np.isnan(res_g["mean"]):
                valid_genre_aucs.append(res_g["mean"])

        summary_rows.extend(
            [
                {
                    "entity": "Usuário",
                    "target": "Idade (anos)",
                    "metric": "R2 (Ridge)",
                    "model": model_name,
                    "mean": age_res["mean"],
                    "std": age_res["std"],
                },
                {
                    "entity": "Usuário",
                    "target": "Atividade log(1+n)",
                    "metric": "R2 (Ridge)",
                    "model": model_name,
                    "mean": act_res["mean"],
                    "std": act_res["std"],
                },
                {
                    "entity": "Usuário",
                    "target": "Gênero (M/F)",
                    "metric": "ROC-AUC (LogReg)",
                    "model": model_name,
                    "mean": gen_res["mean"],
                    "std": gen_res["std"],
                },
                {
                    "entity": "Usuário",
                    "target": "Ocupação (OvR macro)",
                    "metric": "ROC-AUC (LogReg)",
                    "model": model_name,
                    "mean": occ_res["mean"],
                    "std": occ_res["std"],
                },
                {
                    "entity": "Filme",
                    "target": "Ano de lançamento",
                    "metric": "R2 (Ridge)",
                    "model": model_name,
                    "mean": year_res["mean"],
                    "std": year_res["std"],
                },
                {
                    "entity": "Filme",
                    "target": "Popularidade log(1+n)",
                    "metric": "R2 (Ridge)",
                    "model": model_name,
                    "mean": pop_res["mean"],
                    "std": pop_res["std"],
                },
                {
                    "entity": "Filme",
                    "target": "Gêneros (média 18 válidos)",
                    "metric": "ROC-AUC (LogReg)",
                    "model": model_name,
                    "mean": float(np.mean(valid_genre_aucs)),
                    "std": float(np.std(valid_genre_aucs, ddof=1)),
                },
            ]
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(genre_rows)


def compute_space_alignment(
    embeddings_dict: dict[str, NDArray[np.float64]],
    k_neighbors: int = 10,
    metric: str = "cosine",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare latent geometries across models via distance correlations & Top-K Jaccard.

    Invariant to orthogonal rotations, reflections, and uniform scaling.
    Returns:
        spearman_df: pairwise Spearman correlation between pairwise distance vectors.
        pearson_df: pairwise Pearson correlation between pairwise distance vectors.
        jaccard_df: mean Top-K nearest-neighbor Jaccard similarity across all entities.
    """
    names = list(embeddings_dict.keys())
    n_models = len(names)

    dists: dict[str, NDArray[np.float64]] = {}
    neighbors: dict[str, NDArray[np.intp]] = {}

    for name, emb in embeddings_dict.items():
        X = np.asarray(emb, dtype=np.float64)
        # Guard against zero-norm vectors under cosine distance
        if metric == "cosine":
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            X_safe = np.where(norms > 1e-12, X, 1e-12)
        else:
            X_safe = X
        dists[name] = pdist(X_safe, metric=metric)
        nn_model = NearestNeighbors(n_neighbors=k_neighbors + 1, metric=metric)
        nn_model.fit(X_safe)
        _, idx = nn_model.kneighbors(X_safe)
        neighbors[name] = idx[:, 1:]  # exclude self

    spearman_mat = np.ones((n_models, n_models), dtype=np.float64)
    pearson_mat = np.ones((n_models, n_models), dtype=np.float64)
    jaccard_mat = np.ones((n_models, n_models), dtype=np.float64)

    n_entities = len(next(iter(embeddings_dict.values())))

    for i in range(n_models):
        for j in range(i + 1, n_models):
            ni, nj = names[i], names[j]
            rho = float(spearmanr(dists[ni], dists[nj]).statistic)
            r = float(pearsonr(dists[ni], dists[nj]).statistic)
            spearman_mat[i, j] = spearman_mat[j, i] = rho
            pearson_mat[i, j] = pearson_mat[j, i] = r

            nb_i = neighbors[ni]
            nb_j = neighbors[nj]
            jacc_vals = np.empty(n_entities, dtype=np.float64)
            for idx_e in range(n_entities):
                s1 = set(nb_i[idx_e].tolist())
                s2 = set(nb_j[idx_e].tolist())
                jacc_vals[idx_e] = len(s1 & s2) / len(s1 | s2)
            mean_jacc = float(jacc_vals.mean())
            jaccard_mat[i, j] = jaccard_mat[j, i] = mean_jacc

    spearman_df = pd.DataFrame(spearman_mat, index=names, columns=names)
    pearson_df = pd.DataFrame(pearson_mat, index=names, columns=names)
    jaccard_df = pd.DataFrame(jaccard_mat, index=names, columns=names)
    return spearman_df, pearson_df, jaccard_df


def find_nearest_movies(
    embeddings: NDArray[np.float64],
    movies_df: pd.DataFrame,
    query_item_ids: list[int],
    k: int = 5,
    metric: str = "cosine",
) -> dict[str, list[str]]:
    """Return top-k nearest movie titles in latent space for qualitative inspection."""
    movies_sorted = movies_df.sort_values("item_id").reset_index(drop=True)
    X = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X_safe = np.where(norms > 1e-12, X, 1e-12) if metric == "cosine" else X

    nn_model = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(X_safe)
    out: dict[str, list[str]] = {}
    for qid in query_item_ids:
        title = str(movies_sorted.loc[qid, "title"])
        _, idx = nn_model.kneighbors(X_safe[qid : qid + 1])
        nb_ids = [int(i) for i in idx[0] if int(i) != qid][:k]
        out[title] = [str(movies_sorted.loc[i, "title"]) for i in nb_ids]
    return out
