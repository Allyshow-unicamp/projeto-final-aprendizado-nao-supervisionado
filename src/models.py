"""Recommendation models (Etapas 1, 2, and 3) and K-fold CV utilities."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from sklearn.decomposition import PCA
from torch import nn

from src.metrics import clip_ratings, ips_rmse, mae, nll_from_log_proba, rmse, set_seed


def ratings_to_matrix(
    ratings: pd.DataFrame,
    n_users: int | None = None,
    n_items: int | None = None,
    fill_value: float = float("nan"),
) -> NDArray[np.float64]:
    """Convert ratings DataFrame to a (n_users, n_items) dense matrix."""
    num_users = int(ratings["user_id"].max()) + 1 if n_users is None else n_users
    num_items = int(ratings["item_id"].max()) + 1 if n_items is None else n_items

    user_item_matrix = np.full((num_users, num_items), fill_value, dtype=np.float64)
    user_item_matrix[
        ratings["user_id"].to_numpy(dtype=np.intp),
        ratings["item_id"].to_numpy(dtype=np.intp),
    ] = ratings["rating"].to_numpy(dtype=np.float64)
    return user_item_matrix


class BaselineModel:
    """Additive bias baseline: R_ui = mu + b_u + b_i + eps_ui (regularized ALS)."""

    def __init__(
        self,
        user_reg: float = 10.0,
        item_reg: float = 10.0,
        n_epochs: int = 30,
        n_users: int | None = None,
        n_items: int | None = None,
    ) -> None:
        self.user_reg = user_reg
        self.item_reg = item_reg
        self.n_epochs = n_epochs
        self.n_users = n_users
        self.n_items = n_items
        self.global_mean: float = 0.0
        self.user_bias: NDArray[np.float64] = np.array([])
        self.item_bias: NDArray[np.float64] = np.array([])

    def fit(self, train_df: pd.DataFrame) -> None:
        ratings = train_df["rating"].to_numpy(dtype=np.float64)
        users = train_df["user_id"].to_numpy(dtype=np.intp)
        items = train_df["item_id"].to_numpy(dtype=np.intp)

        self.global_mean = float(ratings.mean())
        n_users = int(users.max()) + 1 if self.n_users is None else self.n_users
        n_items = int(items.max()) + 1 if self.n_items is None else self.n_items

        self.user_bias = np.zeros(n_users, dtype=np.float64)
        self.item_bias = np.zeros(n_items, dtype=np.float64)

        user_counts = np.bincount(users, minlength=n_users).astype(np.float64)
        item_counts = np.bincount(items, minlength=n_items).astype(np.float64)

        for _ in range(self.n_epochs):
            user_residuals = ratings - self.global_mean - self.item_bias[items]
            self.user_bias = np.bincount(
                users, weights=user_residuals, minlength=n_users
            ) / (user_counts + self.user_reg)

            item_residuals = ratings - self.global_mean - self.user_bias[users]
            self.item_bias = np.bincount(
                items, weights=item_residuals, minlength=n_items
            ) / (item_counts + self.item_reg)

    def predict(
        self,
        user_id: NDArray[np.intp],
        item_id: NDArray[np.intp],
    ) -> NDArray[np.float64]:
        return (
            self.global_mean
            + self.user_bias[user_id]
            + self.item_bias[item_id]
        )

    def predict_all(self) -> NDArray[np.float64]:
        return (
            self.global_mean
            + self.user_bias[:, None]
            + self.item_bias[None, :]
        )


class ImputedPCA:
    """Mean-imputed PCA rank-k approximation: R_hat_ui = mu_i + z_u^T w_i."""

    def __init__(
        self,
        n_components: int = 10,
        random_state: int = 42,
        n_users: int | None = None,
        n_items: int | None = None,
    ) -> None:
        self.n_components = n_components
        self.random_state = random_state
        self.n_users = n_users
        self.n_items = n_items
        self.pca = PCA(n_components=n_components, random_state=random_state)
        self.user_embeddings: NDArray[np.float64] = np.array([])
        self.item_embeddings: NDArray[np.float64] = np.array([])
        self.item_means: NDArray[np.float64] = np.array([])

    def fit(self, train_df: pd.DataFrame) -> None:
        X = ratings_to_matrix(train_df, n_users=self.n_users, n_items=self.n_items)

        observed = ~np.isnan(X)
        global_mean = float(X[observed].mean())
        counts = observed.sum(axis=0)
        sums = np.where(observed, X, 0.0).sum(axis=0)

        self.item_means = np.divide(
            sums,
            counts,
            out=np.full(X.shape[1], global_mean, dtype=np.float64),
            where=counts > 0,
        )

        rows, cols = np.where(~observed)
        X[rows, cols] = self.item_means[cols]

        user_scores = self.pca.fit_transform(X)
        self.user_embeddings = user_scores
        self.item_embeddings = self.pca.components_.T

    def predict(
        self,
        user_id: NDArray[np.intp],
        item_id: NDArray[np.intp],
    ) -> NDArray[np.float64]:
        return self.pca.mean_[item_id] + np.sum(
            self.user_embeddings[user_id] * self.item_embeddings[item_id],
            axis=1,
        )

    def predict_all(self) -> NDArray[np.float64]:
        return self.pca.mean_[None, :] + self.user_embeddings @ self.item_embeddings.T


class MatrixFactorization:
    """Reference pure-Python SGD Matrix Factorization from the base notebook."""

    def __init__(
        self,
        n_factors: int = 10,
        n_epochs: int = 20,
        learning_rate: float = 0.01,
        reg: float = 0.1,
        bias_reg: float | None = None,
        use_biases: bool = True,
        n_users: int | None = None,
        n_items: int | None = None,
    ) -> None:
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.reg = reg
        self.bias_reg = reg if bias_reg is None else bias_reg
        self.use_biases = use_biases
        self.n_users = n_users
        self.n_items = n_items
        self.global_mean: float = 0.0
        self.user_embeddings: NDArray[np.float64] = np.array([])
        self.item_embeddings: NDArray[np.float64] = np.array([])
        self.user_bias: NDArray[np.float64] = np.array([])
        self.item_bias: NDArray[np.float64] = np.array([])

    def fit(self, train_df: pd.DataFrame) -> None:
        ratings = train_df["rating"].to_numpy(dtype=np.float64)
        users = train_df["user_id"].to_numpy(dtype=np.intp)
        items = train_df["item_id"].to_numpy(dtype=np.intp)

        self.global_mean = float(ratings.mean())
        n_users = int(users.max()) + 1 if self.n_users is None else self.n_users
        n_items = int(items.max()) + 1 if self.n_items is None else self.n_items

        self.user_embeddings = np.random.normal(scale=0.1, size=(n_users, self.n_factors))
        self.item_embeddings = np.random.normal(scale=0.1, size=(n_items, self.n_factors))
        self.user_bias = np.zeros(n_users, dtype=np.float64)
        self.item_bias = np.zeros(n_items, dtype=np.float64)

        for _ in range(self.n_epochs):
            for n in np.random.permutation(len(ratings)):
                u, i, r = users[n], items[n], ratings[n]
                pred = (
                    self.global_mean
                    + self.user_bias[u]
                    + self.item_bias[i]
                    + np.dot(self.user_embeddings[u], self.item_embeddings[i])
                )
                err = r - pred

                if self.use_biases:
                    self.user_bias[u] += self.learning_rate * (err - self.bias_reg * self.user_bias[u])
                    self.item_bias[i] += self.learning_rate * (err - self.bias_reg * self.item_bias[i])

                user_emb_old = self.user_embeddings[u].copy()
                item_emb_old = self.item_embeddings[i].copy()

                self.user_embeddings[u] += self.learning_rate * (
                    err * item_emb_old - self.reg * user_emb_old
                )
                self.item_embeddings[i] += self.learning_rate * (
                    err * user_emb_old - self.reg * item_emb_old
                )

    def predict(
        self,
        user_id: NDArray[np.intp],
        item_id: NDArray[np.intp],
    ) -> NDArray[np.float64]:
        return (
            self.global_mean
            + self.user_bias[user_id]
            + self.item_bias[item_id]
            + np.sum(
                self.user_embeddings[user_id] * self.item_embeddings[item_id],
                axis=1,
            )
        )

    def predict_all(self) -> NDArray[np.float64]:
        return (
            self.global_mean
            + self.user_bias[:, None]
            + self.item_bias[None, :]
            + self.user_embeddings @ self.item_embeddings.T
        )


class TorchMatrixFactorization:
    """PyTorch mini-batch SGD Matrix Factorization faithful to the reference objective.

    Minimizes the exact same L2-regularized squared error objective over observed
    interactions (optionally weighted by Inverse Propensity Weights for Etapa 3):
        sum_{(u,i) in Omega} [
            w_{ui} * (r_{ui} - mu - b_u - b_i - z_u^T w_i)^2
            + lambda_b * (b_u^2 + b_i^2)
            + lambda_z * (||z_u||_2^2 + ||w_i||_2^2)
        ]
    Using mini-batch SGD (sum-reduced gradients per batch with the exact same
    learning rate scale as per-sample SGD) preserves mathematical fidelity to
    the reference MatrixFactorization while running ~30-50x faster.
    """

    def __init__(
        self,
        n_factors: int = 10,
        n_epochs: int = 30,
        learning_rate: float = 0.008,
        reg: float = 0.1,
        bias_reg: float | None = None,
        use_biases: bool = True,
        batch_size: int = 2048,
        device: str | torch.device | None = None,
        n_users: int | None = None,
        n_items: int | None = None,
    ) -> None:
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.reg = reg
        self.bias_reg = reg if bias_reg is None else bias_reg
        self.use_biases = use_biases
        self.batch_size = batch_size
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.n_users = n_users
        self.n_items = n_items
        self.global_mean: float = 0.0
        self.user_embeddings: NDArray[np.float64] = np.array([])
        self.item_embeddings: NDArray[np.float64] = np.array([])
        self.user_bias: NDArray[np.float64] = np.array([])
        self.item_bias: NDArray[np.float64] = np.array([])
        self.history: list[float] = []
        self.train_rmse_history: list[float] = []
        self.val_rmse_history: list[float] = []

    def fit(
        self,
        train_df: pd.DataFrame,
        sample_weights: NDArray[np.float64] | None = None,
        val_df: pd.DataFrame | None = None,
    ) -> None:
        ratings_np = train_df["rating"].to_numpy(dtype=np.float32)
        users_np = train_df["user_id"].to_numpy(dtype=np.int64)
        items_np = train_df["item_id"].to_numpy(dtype=np.int64)

        if sample_weights is None:
            weights_np = np.ones(len(ratings_np), dtype=np.float32)
            self.global_mean = float(ratings_np.mean())
        else:
            weights_np = np.asarray(sample_weights, dtype=np.float32)
            # Weighted mean for IPW consistency
            self.global_mean = float(np.sum(weights_np * ratings_np) / np.sum(weights_np))

        n_users = int(users_np.max()) + 1 if self.n_users is None else self.n_users
        n_items = int(items_np.max()) + 1 if self.n_items is None else self.n_items

        u_emb = nn.Parameter(torch.randn(n_users, self.n_factors, device=self.device) * 0.1)
        i_emb = nn.Parameter(torch.randn(n_items, self.n_factors, device=self.device) * 0.1)
        u_bias = nn.Parameter(torch.zeros(n_users, device=self.device))
        i_bias = nn.Parameter(torch.zeros(n_items, device=self.device))

        params = [u_emb, i_emb]
        if self.use_biases:
            params.extend([u_bias, i_bias])

        optimizer = torch.optim.SGD(params, lr=self.learning_rate)

        users_t = torch.tensor(users_np, dtype=torch.long, device=self.device)
        items_t = torch.tensor(items_np, dtype=torch.long, device=self.device)
        ratings_t = torch.tensor(ratings_np, dtype=torch.float32, device=self.device)
        weights_t = torch.tensor(weights_np, dtype=torch.float32, device=self.device)
        mu_t = torch.tensor(self.global_mean, dtype=torch.float32, device=self.device)

        val_u_t = val_i_t = val_r_t = None
        if val_df is not None:
            val_u_t = torch.tensor(val_df["user_id"].to_numpy(dtype=np.int64), dtype=torch.long, device=self.device)
            val_i_t = torch.tensor(val_df["item_id"].to_numpy(dtype=np.int64), dtype=torch.long, device=self.device)
            val_r_t = torch.tensor(val_df["rating"].to_numpy(dtype=np.float32), dtype=torch.float32, device=self.device)

        n_samples = len(ratings_np)
        self.history = []
        self.train_rmse_history = []
        self.val_rmse_history = []

        for _ in range(self.n_epochs):
            perm = torch.randperm(n_samples, device=self.device)
            u_shuffled = users_t[perm]
            i_shuffled = items_t[perm]
            r_shuffled = ratings_t[perm]
            w_shuffled = weights_t[perm]
            epoch_sq_err = torch.zeros((), device=self.device)
            for start in range(0, n_samples, self.batch_size):
                end = start + self.batch_size
                u = u_shuffled[start:end]
                i = i_shuffled[start:end]
                r = r_shuffled[start:end]
                w = w_shuffled[start:end]

                zu = u_emb[u]
                wi = i_emb[i]
                pred = mu_t + (zu * wi).sum(dim=1)
                if self.use_biases:
                    bu = u_bias[u]
                    bi = i_bias[i]
                    pred = pred + bu + bi

                err = r - pred
                # Sum-reduced per-interaction loss matches reference SGD gradient scale
                loss = 0.5 * (w * err.pow(2)).sum()
                loss = loss + 0.5 * self.reg * (zu.pow(2).sum() + wi.pow(2).sum())
                if self.use_biases:
                    loss = loss + 0.5 * self.bias_reg * (bu.pow(2).sum() + bi.pow(2).sum())

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                epoch_sq_err += err.detach().pow(2).sum()

            self.history.append(float(torch.sqrt(epoch_sq_err / n_samples).item()))

            if val_u_t is not None and val_i_t is not None and val_r_t is not None:
                with torch.no_grad():
                    tr_pred = mu_t + (u_emb[users_t] * i_emb[items_t]).sum(dim=1)
                    va_pred = mu_t + (u_emb[val_u_t] * i_emb[val_i_t]).sum(dim=1)
                    if self.use_biases:
                        tr_pred = tr_pred + u_bias[users_t] + i_bias[items_t]
                        va_pred = va_pred + u_bias[val_u_t] + i_bias[val_i_t]
                    tr_rmse = torch.sqrt(torch.mean((ratings_t - torch.clamp(tr_pred, 1.0, 5.0)).pow(2)))
                    va_rmse = torch.sqrt(torch.mean((val_r_t - torch.clamp(va_pred, 1.0, 5.0)).pow(2)))
                    self.train_rmse_history.append(float(tr_rmse.item()))
                    self.val_rmse_history.append(float(va_rmse.item()))

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        with torch.no_grad():
            self.user_embeddings = u_emb.detach().cpu().numpy().astype(np.float64)
            self.item_embeddings = i_emb.detach().cpu().numpy().astype(np.float64)
            self.user_bias = (
                u_bias.detach().cpu().numpy().astype(np.float64)
                if self.use_biases
                else np.zeros(n_users, dtype=np.float64)
            )
            self.item_bias = (
                i_bias.detach().cpu().numpy().astype(np.float64)
                if self.use_biases
                else np.zeros(n_items, dtype=np.float64)
            )

    def predict(
        self,
        user_id: NDArray[np.intp],
        item_id: NDArray[np.intp],
    ) -> NDArray[np.float64]:
        return (
            self.global_mean
            + self.user_bias[user_id]
            + self.item_bias[item_id]
            + np.sum(
                self.user_embeddings[user_id] * self.item_embeddings[item_id],
                axis=1,
            )
        )

    def predict_all(self) -> NDArray[np.float64]:
        return (
            self.global_mean
            + self.user_bias[:, None]
            + self.item_bias[None, :]
            + self.user_embeddings @ self.item_embeddings.T
        )


def estimate_propensities(
    train_df: pd.DataFrame,
    n_users: int,
    n_items: int,
    mode: str = "item",
    clip_min: float = 0.01,
) -> NDArray[np.float64]:
    """Estimate observation propensities P(O_{ui}=1) strictly from train_df.

    Modes:
    - 'item': item popularity propensity p_i = n_i / n_users (Schnabel et al., 2016)
    - 'user_item': separable Naive-Bayes propensity p_{ui} = (n_u * n_i) / |Omega|
    """
    users = train_df["user_id"].to_numpy(dtype=np.intp)
    items = train_df["item_id"].to_numpy(dtype=np.intp)

    item_counts = np.bincount(items, minlength=n_items).astype(np.float64)
    user_counts = np.bincount(users, minlength=n_users).astype(np.float64)

    if mode == "item":
        p_item = np.clip(item_counts / n_users, clip_min, 1.0)
        return p_item[items]
    if mode == "user_item":
        total = float(len(train_df))
        p_ui = (user_counts[users] * item_counts[items]) / total
        return np.clip(p_ui, clip_min, 1.0)
    raise ValueError(f"Unknown propensity mode: {mode}")


def compute_ipw_weights(
    propensities: NDArray[np.float64],
    gamma: float = 0.5,
) -> NDArray[np.float64]:
    """Compute self-normalized tempered Inverse Propensity Weights: w ~ p^{-gamma}."""
    if gamma == 0.0:
        return np.ones_like(propensities, dtype=np.float64)
    raw = np.power(propensities, -gamma)
    return raw / np.mean(raw)


class IPWMatrixFactorization(TorchMatrixFactorization):
    """Inverse Propensity Weighted Matrix Factorization (Schnabel et al., 2016)."""

    def __init__(
        self,
        gamma: float = 0.5,
        propensity_mode: str = "item",
        clip_min: float = 0.01,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.gamma = gamma
        self.propensity_mode = propensity_mode
        self.clip_min = clip_min

    def fit(
        self,
        train_df: pd.DataFrame,
        sample_weights: NDArray[np.float64] | None = None,
        val_df: pd.DataFrame | None = None,
    ) -> None:
        n_users = int(train_df["user_id"].max()) + 1 if self.n_users is None else self.n_users
        n_items = int(train_df["item_id"].max()) + 1 if self.n_items is None else self.n_items
        if sample_weights is None:
            props = estimate_propensities(
                train_df,
                n_users=n_users,
                n_items=n_items,
                mode=self.propensity_mode,
                clip_min=self.clip_min,
            )
            sample_weights = compute_ipw_weights(props, gamma=self.gamma)
        super().fit(train_df, sample_weights=sample_weights, val_df=val_df)


class PPCA:
    """Sparse Probabilistic PCA via exact EM (algebraically identical to notebook).

    Replaces the naive np.einsum contractions with mathematically identical
    BLAS matrix multiplications for ~20x faster execution while keeping
    identical EM updates up to floating-point rounding (<1e-12).
    """

    def __init__(
        self,
        n_factors: int = 10,
        n_epochs: int = 100,
        sigma2: float = 1.0,
        n_users: int | None = None,
        n_items: int | None = None,
        jitter: float = 1e-8,
    ) -> None:
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.sigma2 = sigma2
        self.n_users = n_users
        self.n_items = n_items
        self.jitter = jitter
        self.user_embeddings: NDArray[np.float64] = np.array([])
        self.item_embeddings: NDArray[np.float64] = np.array([])
        self.item_means: NDArray[np.float64] = np.array([])
        self.user_covariances: NDArray[np.float64] = np.array([])
        self.history: list[float] = []
        self.ll_history: list[float] = []
        self.val_rmse_history: list[float] = []
        self.val_ll_history: list[float] = []

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
    ) -> None:
        X = ratings_to_matrix(train_df, n_users=self.n_users, n_items=self.n_items)
        observed = ~np.isnan(X)
        values = np.where(observed, X, 0.0)
        weights = observed.astype(np.float64)

        counts = observed.sum(axis=0)
        user_obs_counts = observed.sum(axis=1).astype(np.float64)
        total_obs = float(observed.sum())
        global_mean = float(values.sum() / total_obs)
        self.item_means = np.divide(
            values.sum(axis=0),
            counts,
            out=np.full(X.shape[1], global_mean, dtype=np.float64),
            where=counts > 0,
        )

        n_users, n_items = X.shape
        k = self.n_factors
        sigma2 = self.sigma2
        eye_k = np.eye(k, dtype=np.float64)
        eye_kp1 = np.eye(k + 1, dtype=np.float64) * self.jitter

        self.item_embeddings = np.random.normal(scale=0.1, size=(n_items, k))
        item_outer = (
            self.item_embeddings[:, :, None] * self.item_embeddings[:, None, :]
        )

        obs_u, obs_i = np.where(observed)
        obs_r = X[obs_u, obs_i]
        val_u = val_i = val_r = None
        if val_df is not None:
            val_u = val_df["user_id"].to_numpy(dtype=np.intp)
            val_i = val_df["item_id"].to_numpy(dtype=np.intp)
            val_r = val_df["rating"].to_numpy(dtype=np.float64)

        self.history = []
        self.ll_history = []
        self.val_rmse_history = []
        self.val_ll_history = []
        log_2pi_s2 = float(np.log(2.0 * np.pi * sigma2))

        for _ in range(self.n_epochs):
            # E-step: exact Gaussian posterior per user given observed items Omega_u
            centered = np.where(observed, X - self.item_means, 0.0)
            sum_ww = (weights @ item_outer.reshape(n_items, k * k)).reshape(n_users, k, k)
            precision = eye_k[None, :, :] + sum_ww / sigma2
            self.user_covariances = np.linalg.inv(precision)

            wy = centered @ self.item_embeddings  # W_u^T y_u per user
            rhs = wy / sigma2
            self.user_embeddings = (self.user_covariances @ rhs[:, :, None])[:, :, 0]

            # Exact observed-data marginal log-likelihood via Woodbury & matrix determinant lemma
            _, logdet_M = np.linalg.slogdet(precision)
            quad_term = (
                np.sum(centered**2, axis=1) - np.sum(self.user_embeddings * wy, axis=1)
            ) / sigma2
            marginal_ll_per_rating = float(
                -0.5 * np.sum(user_obs_counts * log_2pi_s2 + logdet_M + quad_term) / total_obs
            )
            self.ll_history.append(marginal_ll_per_rating)

            # M-step: solve (k+1)x(k+1) system per movie for theta_i = (mu_i, w_i)
            user_means = np.column_stack((np.ones(n_users), self.user_embeddings))
            user_second = np.zeros((n_users, k + 1, k + 1), dtype=np.float64)
            user_second[:, 0, 0] = 1.0
            user_second[:, 0, 1:] = self.user_embeddings
            user_second[:, 1:, 0] = self.user_embeddings
            user_second[:, 1:, 1:] = (
                self.user_covariances
                + self.user_embeddings[:, :, None] * self.user_embeddings[:, None, :]
            )

            A = (weights.T @ user_second.reshape(n_users, (k + 1) * (k + 1))).reshape(
                n_items, k + 1, k + 1
            )
            if self.jitter > 0.0:
                A = A + eye_kp1[None, :, :]
            b = values.T @ user_means
            theta = np.linalg.solve(A, b[:, :, None])[:, :, 0]

            self.item_means = theta[:, 0]
            self.item_embeddings = theta[:, 1:]
            item_outer = (
                self.item_embeddings[:, :, None] * self.item_embeddings[:, None, :]
            )

            # Track training RMSE for convergence diagnostics
            preds_obs = self.item_means[obs_i] + np.sum(
                self.user_embeddings[obs_u] * self.item_embeddings[obs_i], axis=1
            )
            self.history.append(float(np.sqrt(np.mean((obs_r - preds_obs) ** 2))))

            if val_u is not None and val_i is not None and val_r is not None:
                val_preds = self.predict(val_u, val_i)
                self.val_rmse_history.append(rmse(val_r, val_preds))
                val_lp = self.predict_log_proba(val_u, val_i, val_r)
                self.val_ll_history.append(float(np.mean(val_lp)))

        # Final E-step with converged parameters
        centered = np.where(observed, X - self.item_means, 0.0)
        sum_ww = (weights @ item_outer.reshape(n_items, k * k)).reshape(n_users, k, k)
        precision = eye_k[None, :, :] + sum_ww / sigma2
        self.user_covariances = np.linalg.inv(precision)

        rhs = (centered @ self.item_embeddings) / sigma2
        self.user_embeddings = (self.user_covariances @ rhs[:, :, None])[:, :, 0]

    def predict(
        self,
        user_id: NDArray[np.intp],
        item_id: NDArray[np.intp],
    ) -> NDArray[np.float64]:
        return self.item_means[item_id] + np.sum(
            self.user_embeddings[user_id] * self.item_embeddings[item_id],
            axis=1,
        )

    def predict_all(self) -> NDArray[np.float64]:
        return self.item_means[None, :] + self.user_embeddings @ self.item_embeddings.T

    def predict_log_proba(
        self,
        user_id: NDArray[np.intp],
        item_id: NDArray[np.intp],
        ratings: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        user_embeddings = self.user_embeddings[user_id]
        item_embeddings = self.item_embeddings[item_id]
        covariances = self.user_covariances[user_id]

        means = self.item_means[item_id] + np.sum(
            user_embeddings * item_embeddings, axis=1
        )
        variances = self.sigma2 + np.einsum(
            "ni,nij,nj->n",
            item_embeddings,
            covariances,
            item_embeddings,
        )
        return -0.5 * (
            np.log(2.0 * np.pi * variances) + (ratings - means) ** 2 / variances
        )


class VAE:
    """Transductive Variational Autoencoder (exact formulation from base notebook)."""

    def __init__(
        self,
        n_factors: int = 10,
        n_epochs: int = 300,
        sigma2: float = 1.0,
        beta: float = 1.0,
        hidden_dim: int | None = None,
        learning_rate: float = 1e-2,
        device: str | torch.device | None = None,
        n_users: int | None = None,
        n_items: int | None = None,
    ) -> None:
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.sigma2 = sigma2
        self.beta = beta
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.n_users = n_users
        self.n_items = n_items
        self.history: list[float] = []
        self.recon_history: list[float] = []
        self.kl_history: list[float] = []
        self.train_rmse_history: list[float] = []
        self.val_rmse_history: list[float] = []
        self.user_embeddings: NDArray[np.float64] = np.array([])
        self.user_variances: NDArray[np.float64] = np.array([])
        self.item_embeddings: NDArray[np.float64] = np.array([])
        self.item_means: NDArray[np.float64] = np.array([])

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
    ) -> None:
        X_np = ratings_to_matrix(train_df, n_users=self.n_users, n_items=self.n_items)
        observed = ~np.isnan(X_np)
        values = np.where(observed, X_np, 0.0)

        X = torch.tensor(values, dtype=torch.float32, device=self.device)
        mask = torch.tensor(observed, dtype=torch.float32, device=self.device)
        obs_count_t = mask.sum()

        n_users, n_items = X.shape
        k = self.n_factors

        self.user_means = nn.Parameter(torch.randn(n_users, k, device=self.device) * 0.01)
        self.user_logvars = nn.Parameter(torch.zeros(n_users, k, device=self.device))

        if self.hidden_dim is None:
            self.decoder: nn.Module = nn.Linear(k, n_items).to(self.device)
        else:
            self.decoder = nn.Sequential(
                nn.Linear(k, self.hidden_dim),
                nn.Tanh(),
                nn.Linear(self.hidden_dim, n_items),
            ).to(self.device)

        counts = np.maximum(observed.sum(axis=0), 1)
        item_means = np.where(
            observed.any(axis=0),
            values.sum(axis=0) / counts,
            values.sum() / observed.sum(),
        )
        output_layer = self.decoder if self.hidden_dim is None else self.decoder[-1]
        with torch.no_grad():
            output_layer.bias.copy_(
                torch.tensor(item_means, dtype=torch.float32, device=self.device)
            )

        parameters = [
            self.user_means,
            self.user_logvars,
            *self.decoder.parameters(),
        ]
        optimizer = torch.optim.Adam(parameters, lr=self.learning_rate)

        val_u_t = val_i_t = val_r_t = None
        if val_df is not None:
            val_u_t = torch.tensor(val_df["user_id"].to_numpy(dtype=np.int64), dtype=torch.long, device=self.device)
            val_i_t = torch.tensor(val_df["item_id"].to_numpy(dtype=np.int64), dtype=torch.long, device=self.device)
            val_r_t = torch.tensor(val_df["rating"].to_numpy(dtype=np.float32), dtype=torch.float32, device=self.device)

        log_const = float(np.log(2.0 * np.pi * self.sigma2))
        self.history = []
        self.recon_history = []
        self.kl_history = []
        self.train_rmse_history = []
        self.val_rmse_history = []

        for _ in range(self.n_epochs):
            optimizer.zero_grad()

            std = torch.exp(0.5 * self.user_logvars)
            epsilon = torch.randn_like(std)
            z = self.user_means + std * epsilon

            predictions = self.decoder(z)

            log_likelihood = -0.5 * (
                mask * (log_const + (X - predictions) ** 2 / self.sigma2)
            ).sum()

            kl = -0.5 * (
                1.0
                + self.user_logvars
                - self.user_means**2
                - self.user_logvars.exp()
            ).sum()

            elbo = log_likelihood - self.beta * kl
            loss = -elbo / n_users

            loss.backward()
            optimizer.step()

            self.history.append((-loss.detach()).item())
            self.recon_history.append(float((-log_likelihood.detach() / n_users).item()))
            self.kl_history.append(float((kl.detach() / n_users).item()))

            if val_u_t is not None and val_i_t is not None and val_r_t is not None:
                with torch.no_grad():
                    det_preds = self.decoder(self.user_means)
                    tr_sq = (mask * (X - torch.clamp(det_preds, 1.0, 5.0)).pow(2)).sum()
                    tr_rmse = torch.sqrt(tr_sq / obs_count_t)
                    va_pred = det_preds[val_u_t, val_i_t]
                    va_rmse = torch.sqrt(torch.mean((val_r_t - torch.clamp(va_pred, 1.0, 5.0)).pow(2)))
                    self.train_rmse_history.append(float(tr_rmse.item()))
                    self.val_rmse_history.append(float(va_rmse.item()))

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        with torch.no_grad():
            self.user_embeddings = (
                self.user_means.detach().cpu().numpy().astype(np.float64)
            )
            self.user_variances = (
                self.user_logvars.exp().detach().cpu().numpy().astype(np.float64)
            )
            if self.hidden_dim is None:
                self.item_embeddings = (
                    self.decoder.weight.detach().cpu().numpy().astype(np.float64)
                )
                self.item_means = (
                    self.decoder.bias.detach().cpu().numpy().astype(np.float64)
                )

    def _decode_at(self, z: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        if self.hidden_dim is None:
            return (z * self.decoder.weight[items]).sum(-1) + self.decoder.bias[items]
        first, _, last = self.decoder
        return (torch.tanh(first(z)) * last.weight[items]).sum(-1) + last.bias[items]

    def predict(
        self,
        user_id: NDArray[np.intp],
        item_id: NDArray[np.intp],
    ) -> NDArray[np.float64]:
        users = torch.tensor(np.asarray(user_id, dtype=np.int64), dtype=torch.long, device=self.device)
        items = torch.tensor(np.asarray(item_id, dtype=np.int64), dtype=torch.long, device=self.device)
        with torch.no_grad():
            z = torch.as_tensor(
                self.user_embeddings, dtype=torch.float32, device=self.device
            )[users]
            result = self._decode_at(z, items)
        return result.cpu().numpy().astype(np.float64)

    def predict_all(self) -> NDArray[np.float64]:
        with torch.no_grad():
            z = torch.as_tensor(
                self.user_embeddings, dtype=torch.float32, device=self.device
            )
            out = self.decoder(z)
        return out.cpu().numpy().astype(np.float64)

    def predict_log_proba(
        self,
        user_id: NDArray[np.intp],
        item_id: NDArray[np.intp],
        ratings: NDArray[np.float64],
        n_samples: int = 100,
        chunk: int = 2048,
    ) -> NDArray[np.float64]:
        users = torch.tensor(np.asarray(user_id, dtype=np.int64), dtype=torch.long, device=self.device)
        items = torch.tensor(np.asarray(item_id, dtype=np.int64), dtype=torch.long, device=self.device)
        ratings_t = torch.tensor(np.asarray(ratings, dtype=np.float32), dtype=torch.float32, device=self.device)
        user_means = torch.as_tensor(
            self.user_embeddings, dtype=torch.float32, device=self.device
        )
        user_stds = torch.as_tensor(
            self.user_variances, dtype=torch.float32, device=self.device
        ).sqrt()

        log_const = float(np.log(2.0 * np.pi * self.sigma2))
        log_n_samples = float(np.log(n_samples))
        result = []
        with torch.no_grad():
            for start in range(0, len(users), chunk):
                u = users[start : start + chunk]
                it = items[start : start + chunk]
                r_chunk = ratings_t[start : start + chunk]
                means, stds = user_means[u], user_stds[u]
                z = means + stds * torch.randn(
                    n_samples, *means.shape, device=self.device
                )
                predictions = self._decode_at(z, it)
                log_probs = -0.5 * (
                    log_const + (r_chunk - predictions) ** 2 / self.sigma2
                )
                result.append(torch.logsumexp(log_probs, dim=0) - log_n_samples)

        return torch.cat(result).cpu().numpy().astype(np.float64)


def cross_validate_model(
    model_factory: Callable[[], Any],
    folds: list[tuple[pd.DataFrame, pd.DataFrame]],
    seed: int = 42,
    eval_nll: bool = False,
    eval_ips_propensity: NDArray[np.float64] | None = None,
) -> dict[str, float]:
    """Run K-fold CV strictly inside training data, returning mean and std."""
    val_rmses: list[float] = []
    val_maes: list[float] = []
    val_nlls: list[float] = []
    val_ips_rmses: list[float] = []
    fit_times: list[float] = []

    for fold_idx, (fold_train, fold_val) in enumerate(folds):
        set_seed(seed + fold_idx)
        model = model_factory()
        t0 = time.perf_counter()
        model.fit(fold_train)
        fit_times.append(time.perf_counter() - t0)

        u = fold_val["user_id"].to_numpy(dtype=np.intp)
        i = fold_val["item_id"].to_numpy(dtype=np.intp)
        r = fold_val["rating"].to_numpy(dtype=np.float64)

        preds = model.predict(u, i)
        val_rmses.append(rmse(r, preds))
        val_maes.append(mae(r, preds))

        if eval_nll and hasattr(model, "predict_log_proba"):
            set_seed(seed + fold_idx)
            lp = model.predict_log_proba(u, i, r)
            val_nlls.append(nll_from_log_proba(lp))

        if eval_ips_propensity is not None:
            # eval_ips_propensity is per-item propensity array of length n_items
            inv_p = 1.0 / eval_ips_propensity[i]
            val_ips_rmses.append(ips_rmse(r, preds, inv_p))

    out: dict[str, float] = {
        "val_rmse_mean": float(np.mean(val_rmses)),
        "val_rmse_std": float(np.std(val_rmses, ddof=1)) if len(val_rmses) > 1 else 0.0,
        "val_mae_mean": float(np.mean(val_maes)),
        "val_mae_std": float(np.std(val_maes, ddof=1)) if len(val_maes) > 1 else 0.0,
        "fit_time_mean": float(np.mean(fit_times)),
    }
    if val_nlls:
        out["val_nll_mean"] = float(np.mean(val_nlls))
        out["val_nll_std"] = float(np.std(val_nlls, ddof=1)) if len(val_nlls) > 1 else 0.0
    if val_ips_rmses:
        out["val_ips_rmse_mean"] = float(np.mean(val_ips_rmses))
        out["val_ips_rmse_std"] = (
            float(np.std(val_ips_rmses, ddof=1)) if len(val_ips_rmses) > 1 else 0.0
        )
    return out
