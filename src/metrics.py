"""Metrics, K-fold user-stratified CV splits, Top-K ranking, and bootstrap CIs."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray


def set_seed(seed: int = 42) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clip_ratings(prediction: NDArray[np.float64] | Any) -> NDArray[np.float64]:
    """Clip predicted ratings to the valid MovieLens scale [1, 5]."""
    return np.clip(np.asarray(prediction, dtype=np.float64), 1.0, 5.0)


def rmse(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    """Root Mean Squared Error with predictions clipped to [1, 5]."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = clip_ratings(y_pred)
    return float(np.sqrt(np.mean((y_t - y_p) ** 2)))


def mae(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    """Mean Absolute Error with predictions clipped to [1, 5]."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = clip_ratings(y_pred)
    return float(np.mean(np.abs(y_t - y_p)))


def ips_rmse(
    y_true: NDArray[np.float64],
    y_pred: NDArray[np.float64],
    inv_propensity: NDArray[np.float64],
) -> float:
    """Self-normalized Inverse Propensity Scored RMSE (Schnabel et al., 2016)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = clip_ratings(y_pred)
    w = np.asarray(inv_propensity, dtype=np.float64)
    return float(np.sqrt(np.sum(w * (y_t - y_p) ** 2) / np.sum(w)))


def nll_from_log_proba(log_proba: NDArray[np.float64]) -> float:
    """Mean Negative Log-Likelihood from per-sample log predictive densities."""
    return float(-np.mean(np.asarray(log_proba, dtype=np.float64)))


def make_user_stratified_kfold(
    train_df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Create K user-stratified folds inside train_df.

    Preserves the same structural constraints as `split_ratings`:
    - Every user's interactions are partitioned evenly across the K folds.
    - Every item present in `train_df` appears at least once in each fold's
      training split (items whose ratings would all land in a validation fold
      have their first occurrence kept in that fold's training split).
    """
    df = (
        train_df.sample(frac=1.0, random_state=seed)
        .sort_values("user_id", kind="stable")
        .reset_index(drop=True)
    )
    fold_ids = (df.groupby("user_id").cumcount() % n_splits).to_numpy()
    first_item_idx = df.groupby("item_id").head(1).index.to_numpy()

    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for k in range(n_splits):
        val_mask = fold_ids == k
        # Ensure every item present in train_df appears at least once in fold_train
        items_in_train = set(df.loc[~val_mask, "item_id"].unique())
        all_items = set(df["item_id"].unique())
        missing_items = all_items - items_in_train
        if missing_items:
            move_mask = df["item_id"].isin(missing_items)
            # Move first occurrence of each missing item to fold_train
            first_missing = df.loc[move_mask].groupby("item_id").head(1).index
            val_mask[first_missing] = False
        # Also ensure first_item_idx safety check
        assert len(set(df.loc[~val_mask, "item_id"].unique())) == len(all_items), (
            f"Fold {k} lost items from training set!"
        )
        fold_train = df.loc[~val_mask].reset_index(drop=True)
        fold_val = df.loc[val_mask].reset_index(drop=True)
        folds.append((fold_train, fold_val))

    return folds


def bootstrap_ci(
    metric_fn: Callable[[NDArray[np.float64], NDArray[np.float64]], float],
    y_true: NDArray[np.float64],
    y_pred: NDArray[np.float64],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute point estimate and percentile bootstrap CI for a paired metric."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    point = float(metric_fn(y_t, y_p))

    rng = np.random.default_rng(seed)
    n = len(y_t)
    boot_vals = np.empty(n_boot, dtype=np.float64)

    # Fast vectorized path for RMSE / MAE when applicable
    if metric_fn is rmse:
        sq_err = (y_t - clip_ratings(y_p)) ** 2
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boot_vals[b] = np.sqrt(sq_err[idx].mean())
    elif metric_fn is mae:
        abs_err = np.abs(y_t - clip_ratings(y_p))
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boot_vals[b] = abs_err[idx].mean()
    else:
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boot_vals[b] = float(metric_fn(y_t[idx], y_p[idx]))

    low = float(np.percentile(boot_vals, 100.0 * alpha / 2.0))
    high = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "boot_std": float(np.std(boot_vals, ddof=1)),
    }


def bootstrap_mean_ci(
    values: NDArray[np.float64],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean and percentile bootstrap CI for a 1D array of observations."""
    vals = np.asarray(values, dtype=np.float64)
    point = float(np.mean(vals))
    rng = np.random.default_rng(seed)
    n = len(vals)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_vals[b] = vals[idx].mean()
    low = float(np.percentile(boot_vals, 100.0 * alpha / 2.0))
    high = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "boot_std": float(np.std(boot_vals, ddof=1)),
    }


def predict_full_matrix(
    model: Any,
    n_users: int,
    n_items: int,
) -> NDArray[np.float64]:
    """Predict the full (n_users, n_items) rating matrix cleanly."""
    if hasattr(model, "predict_all"):
        return np.asarray(model.predict_all(), dtype=np.float64)

    all_u = np.repeat(np.arange(n_users, dtype=np.intp), n_items)
    all_i = np.tile(np.arange(n_items, dtype=np.intp), n_users)
    preds = model.predict(all_u, all_i)
    return np.asarray(preds, dtype=np.float64).reshape(n_users, n_items)


def evaluate_ranking_top_k(
    model: Any,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_users: int,
    n_items: int,
    k: int = 10,
    relevance_threshold: float = 4.0,
) -> dict[str, Any]:
    """Evaluate Top-K recommendation lists for all users with >=1 relevant test item.

    Protocol definition:
    - Candidate items for user u: all items NOT rated by user u in train_df.
    - Relevant items (hits): items in test_df for user u with rating >= relevance_threshold (4.0).
    - Ranking score: unclipped predicted rating R_hat_{ui} (breaks ties above 5.0).
    - Metrics: Precision@K, Hit-Rate@K, NDCG@K (averaged over users with >=1 relevant item).
    """
    scores = predict_full_matrix(model, n_users, n_items).copy()

    # Mask out items seen in training for each user
    train_u = train_df["user_id"].to_numpy(dtype=np.intp)
    train_i = train_df["item_id"].to_numpy(dtype=np.intp)
    scores[train_u, train_i] = -np.inf

    # Extract Top-K indices per user sorted descending by predicted score
    topk_part = np.argpartition(-scores, kth=k, axis=1)[:, :k]
    row_idx = np.arange(n_users)[:, None]
    topk_scores = scores[row_idx, topk_part]
    order = np.argsort(-topk_scores, axis=1)
    topk_items = topk_part[row_idx, order]

    # Relevant items per user in test set
    rel_df = test_df[test_df["rating"] >= relevance_threshold]
    user_rel: dict[int, set[int]] = (
        rel_df.groupby("user_id")["item_id"].apply(set).to_dict()
    )

    # Precompute DCG discounts
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))

    precisions = []
    hit_rates = []
    ndcgs = []
    eval_users = []

    for u in range(n_users):
        rel_set = user_rel.get(u)
        if not rel_set:
            continue
        eval_users.append(u)
        recs = topk_items[u]
        hits_vec = np.array([1.0 if int(i) in rel_set else 0.0 for i in recs], dtype=np.float64)
        n_hits = float(hits_vec.sum())
        precisions.append(n_hits / k)
        hit_rates.append(1.0 if n_hits > 0 else 0.0)

        dcg = float(np.sum(hits_vec * discounts))
        ideal_hits = min(k, len(rel_set))
        idcg = float(np.sum(discounts[:ideal_hits]))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    prec_arr = np.asarray(precisions, dtype=np.float64)
    hr_arr = np.asarray(hit_rates, dtype=np.float64)
    ndcg_arr = np.asarray(ndcgs, dtype=np.float64)

    # Catalogue coverage & average training popularity of Top-K recommendations
    item_pop = np.bincount(train_i, minlength=n_items).astype(np.float64)
    unique_recommended = len(np.unique(topk_items))
    coverage = unique_recommended / n_items
    mean_rec_pop = float(np.mean(item_pop[topk_items]))

    return {
        f"precision@{k}": float(prec_arr.mean()),
        f"hit_rate@{k}": float(hr_arr.mean()),
        f"ndcg@{k}": float(ndcg_arr.mean()),
        "n_eval_users": len(eval_users),
        f"coverage@{k}": float(coverage),
        f"mean_rec_pop@{k}": mean_rec_pop,
        "per_user_precision": prec_arr,
        "per_user_hit_rate": hr_arr,
        "per_user_ndcg": ndcg_arr,
        "topk_items": topk_items,
    }


def evaluate_model_complete(
    model: Any,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_users: int,
    n_items: int,
    k_top: int = 10,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full test-set evaluation: RMSE, MAE, NLL (if available), Top-10, CIs & timing."""
    users = test_df["user_id"].to_numpy(dtype=np.intp)
    items = test_df["item_id"].to_numpy(dtype=np.intp)
    ratings = test_df["rating"].to_numpy(dtype=np.float64)

    t0 = time.perf_counter()
    preds = model.predict(users, items)
    infer_time = time.perf_counter() - t0

    rmse_ci = bootstrap_ci(rmse, ratings, preds, n_boot=n_boot, seed=seed)
    mae_ci = bootstrap_ci(mae, ratings, preds, n_boot=n_boot, seed=seed)

    result: dict[str, Any] = {
        "rmse": rmse_ci["mean"],
        "rmse_ci_low": rmse_ci["ci_low"],
        "rmse_ci_high": rmse_ci["ci_high"],
        "mae": mae_ci["mean"],
        "mae_ci_low": mae_ci["ci_low"],
        "mae_ci_high": mae_ci["ci_high"],
        "nll": np.nan,
        "nll_ci_low": np.nan,
        "nll_ci_high": np.nan,
        "infer_time_sec": infer_time,
    }

    if hasattr(model, "predict_log_proba"):
        set_seed(seed)
        log_proba = model.predict_log_proba(users, items, ratings)
        nll_ci = bootstrap_mean_ci(-log_proba, n_boot=n_boot, seed=seed)
        result["nll"] = nll_ci["mean"]
        result["nll_ci_low"] = nll_ci["ci_low"]
        result["nll_ci_high"] = nll_ci["ci_high"]

    rank = evaluate_ranking_top_k(
        model, train_df, test_df, n_users, n_items, k=k_top
    )
    p_ci = bootstrap_mean_ci(rank["per_user_precision"], n_boot=n_boot, seed=seed)
    h_ci = bootstrap_mean_ci(rank["per_user_hit_rate"], n_boot=n_boot, seed=seed)
    n_ci = bootstrap_mean_ci(rank["per_user_ndcg"], n_boot=n_boot, seed=seed)

    result.update(
        {
            f"precision@{k_top}": p_ci["mean"],
            f"precision@{k_top}_ci_low": p_ci["ci_low"],
            f"precision@{k_top}_ci_high": p_ci["ci_high"],
            f"hit_rate@{k_top}": h_ci["mean"],
            f"hit_rate@{k_top}_ci_low": h_ci["ci_low"],
            f"hit_rate@{k_top}_ci_high": h_ci["ci_high"],
            f"ndcg@{k_top}": n_ci["mean"],
            f"ndcg@{k_top}_ci_low": n_ci["ci_low"],
            f"ndcg@{k_top}_ci_high": n_ci["ci_high"],
            f"coverage@{k_top}": rank[f"coverage@{k_top}"],
            f"mean_rec_pop@{k_top}": rank[f"mean_rec_pop@{k_top}"],
            "n_eval_users": rank["n_eval_users"],
        }
    )
    return result


def format_ci(mean: float, low: float, high: float, decimals: int = 4) -> str:
    """Format point estimate with 95% confidence interval."""
    if np.isnan(mean):
        return "—"
    return f"{mean:.{decimals}f} [{low:.{decimals}f}, {high:.{decimals}f}]"


def save_table(
    df: pd.DataFrame,
    name: str,
    tables_dir: str | Path = "./results/tables",
    float_format: str = "%.4f",
) -> Path:
    """Save DataFrame as CSV, Markdown, and LaTeX under results/tables/."""
    out_dir = Path(tables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / f"{name}.csv"
    md_path = out_dir / f"{name}.md"
    tex_path = out_dir / f"{name}.tex"

    df.to_csv(csv_path, index=False)

    # Markdown table without external tabulate dependency
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            val = row[c]
            if isinstance(val, (float, np.floating)):
                cells.append("—" if np.isnan(val) else f"{val:.4f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Simple clean LaTeX table
    col_spec = "l" + "r" * (len(cols) - 1)
    tex_lines = [
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(str(c).replace("_", "\\_").replace("%", "\\%") for c in cols) + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            val = row[c]
            if isinstance(val, (float, np.floating)):
                cells.append("--" if np.isnan(val) else f"{val:.4f}")
            else:
                cells.append(str(val).replace("_", "\\_").replace("%", "\\%"))
        tex_lines.append(" & ".join(cells) + " \\\\")
    tex_lines.extend(["\\bottomrule", "\\end{tabular}"])
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    return csv_path
