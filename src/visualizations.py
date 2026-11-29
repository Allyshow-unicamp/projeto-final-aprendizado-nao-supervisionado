"""Extra static scientific visualizations for the MC847 Final Project.

Generates 8 non-redundant, publication-grade figures (PNG 300 DPI + vector PDF)
using only Matplotlib and Seaborn, organized under `results/figures_extra/`:
  - training/
      1. training_validation_curves.{png,pdf}
      2. vae_loss_decomposition.{png,pdf}
      3. ppca_convergence.{png,pdf}
  - optimization/
      4. cv_fold_boxplots.{png,pdf}
      5. parallel_coordinates.{png,pdf}
  - evaluation/
      6. ranking_at_k.{png,pdf}
      7. residual_distribution.{png,pdf}
      8. lorenz_gini.{png,pdf}

Run via:
    uv run python -m src.visualizations
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib.cm import ScalarMappable
from numpy.typing import NDArray
from scipy.stats import skew

from src.metrics import (
    clip_ratings,
    evaluate_ranking_top_k,
    make_user_stratified_kfold,
    rmse,
    save_table,
    set_seed,
)
from src.models import (
    PPCA,
    VAE,
    BaselineModel,
    ImputedPCA,
    IPWMatrixFactorization,
    TorchMatrixFactorization,
)

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = Path("./data")
RESULTS_DIR = Path("./results")
EXTRA_FIG_DIR = RESULTS_DIR / "figures_extra"
TAB_DIR = RESULTS_DIR / "tables"

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.0,
    }
)


def save_extra_fig(fig: plt.Figure, subdir: str, name: str) -> tuple[Path, Path]:
    """Save figure as both 300 DPI PNG and vector PDF under results/figures_extra/<subdir>/."""
    out_dir = EXTRA_FIG_DIR / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{name}.png"
    pdf_path = out_dir / f"{name}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def load_ratings_and_splits(
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, list[tuple[pd.DataFrame, pd.DataFrame]], int, int]:
    """Load MovieLens 100K and reproduce the exact notebook split & 5-fold CV."""
    ratings = pd.read_csv(
        DATA_DIR / "ml-100k" / "u.data",
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
        dtype={"user_id": np.int32, "item_id": np.int32, "rating": np.float32, "timestamp": np.int64},
    )
    ratings["user_id"] -= 1
    ratings["item_id"] -= 1

    n_users = int(ratings["user_id"].max()) + 1
    n_items = int(ratings["item_id"].max()) + 1

    # Exact `split_ratings` logic from unsupervised_assignment_2s2026.ipynb
    df = (
        ratings.sample(frac=1, random_state=seed)
        .sort_values("user_id", kind="stable")
        .reset_index(drop=True)
    )
    grouped = df.groupby("user_id")
    pos = (grouped.cumcount() / grouped["user_id"].transform("count")).to_numpy()
    splits = np.zeros(len(df), dtype=np.int8)
    splits[pos >= 0.8] = 1
    first_appearance = df.groupby("item_id").head(1).index
    splits[first_appearance] = 0

    train_df = df.iloc[splits == 0].reset_index(drop=True)
    test_df = df.iloc[splits == 1].reset_index(drop=True)
    cv_folds = make_user_stratified_kfold(train_df, n_splits=5, seed=seed)
    return train_df, test_df, cv_folds, n_users, n_items


# =============================================================================
# 1. Curvas de treinamento e validação (MF, MF-IPW, VAE Linear, VAE Não Linear)
# =============================================================================
def plot_training_validation_curves(
    fold_train: pd.DataFrame,
    fold_val: pd.DataFrame,
    n_users: int,
    n_items: int,
) -> dict[str, Any]:
    """Plot Train vs Validation RMSE over epochs strictly inside Fold 1 (zero test leakage)."""
    models_spec: list[tuple[str, Any]] = [
        (
            "MF (com vieses, k=40)",
            TorchMatrixFactorization(
                n_factors=40,
                n_epochs=45,
                learning_rate=0.008,
                reg=0.1,
                bias_reg=0.05,
                use_biases=True,
                batch_size=2048,
                device=DEVICE,
                n_users=n_users,
                n_items=n_items,
            ),
        ),
        (
            r"MF-IPW ($\gamma=0.25$, k=40)",
            IPWMatrixFactorization(
                gamma=0.25,
                propensity_mode="item",
                clip_min=0.01,
                n_factors=40,
                n_epochs=45,
                learning_rate=0.008,
                reg=0.1,
                bias_reg=0.05,
                use_biases=True,
                batch_size=2048,
                device=DEVICE,
                n_users=n_users,
                n_items=n_items,
            ),
        ),
        (
            r"VAE Linear (k=20, $\sigma^2=2.0$)",
            VAE(
                n_factors=20,
                n_epochs=500,
                sigma2=2.0,
                beta=1.0,
                hidden_dim=None,
                learning_rate=1e-2,
                device=DEVICE,
                n_users=n_users,
                n_items=n_items,
            ),
        ),
        (
            r"VAE Não Linear (k=20, h=64, Tanh)",
            VAE(
                n_factors=20,
                n_epochs=500,
                sigma2=2.0,
                beta=1.0,
                hidden_dim=64,
                learning_rate=1e-2,
                device=DEVICE,
                n_users=n_users,
                n_items=n_items,
            ),
        ),
    ]

    fitted: dict[str, Any] = {}
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    for ax, (title, model) in zip(axes.flat, models_spec):
        set_seed(SEED)
        model.fit(fold_train, val_df=fold_val)
        fitted[title] = model

        tr = np.asarray(model.train_rmse_history, dtype=np.float64)
        va = np.asarray(model.val_rmse_history, dtype=np.float64)
        epochs = np.arange(1, len(tr) + 1)

        best_ep = int(np.argmin(va)) + 1
        best_val = float(va[best_ep - 1])
        final_gap = float(va[-1] - tr[-1])

        ax.plot(epochs, tr, label="Treino (Fold 1)", color="#1f77b4", linewidth=2.0)
        ax.plot(epochs, va, label="Validação (Fold 1)", color="#d62728", linestyle="--", linewidth=2.0)
        ax.axvline(best_ep, color="gray", linestyle=":", linewidth=1.3)
        ax.scatter([best_ep], [best_val], color="#d62728", s=55, zorder=5, label=f"Melhor Val: {best_val:.4f} (ep {best_ep})")
        ax.fill_between(epochs, tr, va, color="#d62728", alpha=0.07)

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Época")
        ax.set_ylabel("RMSE (clip [1, 5])")
        ax.text(
            0.97,
            0.06,
            f"Gap final (Val - Treino): {final_gap:+.4f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.8,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
        )
        ax.legend(loc="upper right", frameon=True)

    fig.suptitle(
        "Curvas de Treinamento vs. Validação (Fold 1 — Sem Vazamento do Conjunto de Teste)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    save_extra_fig(fig, "training", "training_validation_curves")
    return fitted


# =============================================================================
# 2. Decomposição da função de perda do VAE (Reconstrução, KL e ELBO)
# =============================================================================
def plot_vae_loss_decomposition(
    fold_train: pd.DataFrame,
    n_users: int,
    n_items: int,
) -> None:
    """Decompose VAE loss into Reconstruction NLL, KL divergence, and ELBO."""
    configs = [
        (r"VAE Linear ($\beta=1.0$)", None, 1.0, "#1f77b4", "-"),
        (r"VAE Não Linear ($h=64, \beta=1.0$)", 64, 1.0, "#d62728", "-"),
        (r"VAE Não Linear ($h=64, \beta=0.1$)", 64, 0.1, "#ff7f0e", "--"),
        (r"VAE Não Linear ($h=64, \beta=5.0$)", 64, 5.0, "#9467bd", "-."),
    ]

    records = []
    for label, hdim, beta_v, color, ls in configs:
        set_seed(SEED)
        m = VAE(
            n_factors=20,
            n_epochs=500,
            sigma2=2.0,
            beta=beta_v,
            hidden_dim=hdim,
            learning_rate=1e-2,
            device=DEVICE,
            n_users=n_users,
            n_items=n_items,
        )
        m.fit(fold_train)
        records.append((label, color, ls, m))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    epochs = np.arange(1, 501)

    for label, color, ls, m in records:
        axes[0].plot(epochs, m.recon_history, label=label, color=color, linestyle=ls, linewidth=1.9)
        axes[1].plot(
            epochs,
            m.kl_history,
            label=f"{label} (final={m.kl_history[-1]:.2f})",
            color=color,
            linestyle=ls,
            linewidth=1.9,
        )
        axes[2].plot(epochs, m.history, label=label, color=color, linestyle=ls, linewidth=1.9)

    axes[0].set_title("(a) Erro de Reconstrução ($-\\mathbb{E}_q[\\log p(R\\mid Z)]$ / usuário)")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("NLL de Reconstrução (menor = melhor ajuste)")
    axes[0].legend(loc="upper right", fontsize=8.2)

    axes[1].set_title(r"(b) Divergência $\mathrm{KL}(q_\phi(z_u) \| \mathcal{N}(0, I_k))$ / usuário")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("KL por usuário (nats)")
    axes[1].axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    axes[1].legend(loc="upper left", fontsize=8.0)

    axes[2].set_title("(c) ELBO Ponderado ($\\mathcal{L}_u = \\mathrm{LogLik} - \\beta\\,\\mathrm{KL}$)")
    axes[2].set_xlabel("Época")
    axes[2].set_ylabel("ELBO por usuário (maior = melhor)")
    axes[2].legend(loc="lower right", fontsize=8.2)

    fig.suptitle(
        "Decomposição da Função Objetivo do VAE (k=20, $\\sigma^2$=2.0 — Investigação de Regularização e Posterior Collapse)",
        fontsize=13.0,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    save_extra_fig(fig, "training", "vae_loss_decomposition")


# =============================================================================
# 3. Convergência do PPCA (Log-verossimilhança ao longo das iterações EM)
# =============================================================================
def plot_ppca_convergence(
    fold_train: pd.DataFrame,
    fold_val: pd.DataFrame,
    n_users: int,
    n_items: int,
) -> None:
    """Plot exact marginal train log-likelihood, val predictive log-likelihood, and EM delta."""
    ppca_specs = [
        (r"PPCA ótimo RMSE ($k=20, \sigma^2=2.0$)", 20, 2.0, "#1f77b4", "-"),
        (r"PPCA intermediário ($k=10, \sigma^2=2.0$)", 10, 2.0, "#2ca02c", "--"),
        (r"PPCA ótimo NLL ($k=2, \sigma^2=1.0$)", 2, 1.0, "#d62728", "-."),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for label, k, s2, color, ls in ppca_specs:
        set_seed(SEED)
        m = PPCA(n_factors=k, n_epochs=80, sigma2=s2, n_users=n_users, n_items=n_items)
        m.fit(fold_train, val_df=fold_val)

        iters = np.arange(1, len(m.ll_history) + 1)
        ll_tr = np.asarray(m.ll_history, dtype=np.float64)
        ll_va = np.asarray(m.val_ll_history, dtype=np.float64)
        deltas = np.maximum(np.abs(np.diff(ll_tr)), 1e-12)

        axes[0].plot(iters, ll_tr, label=label, color=color, linestyle=ls, linewidth=2.0)
        axes[1].plot(iters, ll_va, label=label, color=color, linestyle=ls, linewidth=2.0)
        axes[2].plot(iters[1:], deltas, label=label, color=color, linestyle=ls, linewidth=1.8)

    axes[0].set_title("(a) Log-Verossimilhança Marginal (Treino EM)")
    axes[0].set_xlabel("Iteração EM")
    axes[0].set_ylabel(r"$\frac{1}{|\Omega_{\mathrm{tr}}|}\sum_u \log p(R_u \mid \theta)$")
    axes[0].legend(loc="lower right", fontsize=8.3)

    axes[1].set_title("(b) Log-Verossimilhança Preditiva (Validação)")
    axes[1].set_xlabel("Iteração EM")
    axes[1].set_ylabel(r"$\frac{1}{|\Omega_{\mathrm{val}}|}\sum \log p(r_{ui} \mid R_u, \theta)$")
    axes[1].legend(loc="lower right", fontsize=8.3)

    axes[2].set_yscale("log")
    axes[2].set_title(r"(c) Taxa de Convergência ($|\Delta \mathcal{L}_t|$ em escala log)")
    axes[2].set_xlabel("Iteração EM")
    axes[2].set_ylabel(r"$|\mathcal{L}_t - \mathcal{L}_{t-1}|$")
    axes[2].axhline(1e-4, color="gray", linestyle=":", linewidth=1.2, label="Limiar $10^{-4}$")
    axes[2].legend(loc="upper right", fontsize=8.3)

    fig.suptitle(
        "Convergência e Estabilidade do Algoritmo EM no PPCA Esparso (Fold 1)",
        fontsize=13.0,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    save_extra_fig(fig, "training", "ppca_convergence")


# =============================================================================
# 4. Boxplot dos 5 folds de validação cruzada (com os 5 pontos individuais)
# =============================================================================
def plot_cv_fold_boxplots(
    cv_folds: list[tuple[pd.DataFrame, pd.DataFrame]],
    n_users: int,
    n_items: int,
) -> pd.DataFrame:
    """Evaluate all 8 best-CV model configs across the 5 folds and plot boxplots + 5 points."""
    model_factories: list[tuple[str, Any]] = [
        ("MF (com vieses)", lambda: TorchMatrixFactorization(n_factors=40, n_epochs=30, learning_rate=0.008, reg=0.1, bias_reg=0.05, use_biases=True, batch_size=2048, device=DEVICE, n_users=n_users, n_items=n_items)),
        ("MF-IPW (γ=0.25)", lambda: IPWMatrixFactorization(gamma=0.25, propensity_mode="item", clip_min=0.01, n_factors=40, n_epochs=30, learning_rate=0.008, reg=0.1, bias_reg=0.05, use_biases=True, batch_size=2048, device=DEVICE, n_users=n_users, n_items=n_items)),
        ("Baseline Aditiva", lambda: BaselineModel(user_reg=5.0, item_reg=3.0, n_epochs=30, n_users=n_users, n_items=n_items)),
        ("PPCA (EM)", lambda: PPCA(n_factors=20, n_epochs=40, sigma2=2.0, n_users=n_users, n_items=n_items)),
        ("MF (sem vieses)", lambda: TorchMatrixFactorization(n_factors=40, n_epochs=30, learning_rate=0.008, reg=0.1, use_biases=False, batch_size=2048, device=DEVICE, n_users=n_users, n_items=n_items)),
        ("VAE Linear", lambda: VAE(n_factors=20, n_epochs=500, sigma2=2.0, beta=1.0, hidden_dim=None, learning_rate=1e-2, device=DEVICE, n_users=n_users, n_items=n_items)),
        ("VAE Não Linear", lambda: VAE(n_factors=20, n_epochs=500, sigma2=2.0, beta=1.0, hidden_dim=64, learning_rate=1e-2, device=DEVICE, n_users=n_users, n_items=n_items)),
        ("PCA Imputado", lambda: ImputedPCA(n_components=10, random_state=SEED, n_users=n_users, n_items=n_items)),
    ]

    rows = []
    for name, factory in model_factories:
        for f_idx, (ftr, fva) in enumerate(cv_folds):
            set_seed(SEED + f_idx)
            m = factory()
            m.fit(ftr)
            preds = m.predict(
                fva["user_id"].to_numpy(dtype=np.intp),
                fva["item_id"].to_numpy(dtype=np.intp),
            )
            score = rmse(fva["rating"].to_numpy(dtype=np.float64), preds)
            rows.append({"Modelo": name, "Fold": f"Fold {f_idx + 1}", "Val RMSE": score})

    df_folds = pd.DataFrame(rows)
    save_table(df_folds, "cv_fold_scores")

    order = df_folds.groupby("Modelo")["Val RMSE"].mean().sort_values().index.tolist()
    stats = df_folds.groupby("Modelo")["Val RMSE"].agg(["mean", "std"]).loc[order]

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    sns.boxplot(
        data=df_folds,
        x="Val RMSE",
        y="Modelo",
        order=order,
        width=0.52,
        color="#d9e6f2",
        boxprops={"edgecolor": "#2c5f8a", "linewidth": 1.4},
        medianprops={"color": "#1b3a57", "linewidth": 2.0},
        whiskerprops={"color": "#2c5f8a", "linewidth": 1.2},
        capprops={"color": "#2c5f8a", "linewidth": 1.2},
        showfliers=False,
        ax=ax,
    )
    sns.stripplot(
        data=df_folds,
        x="Val RMSE",
        y="Modelo",
        hue="Fold",
        order=order,
        size=7.5,
        jitter=0.12,
        edgecolor="black",
        linewidth=0.6,
        palette="Set1",
        ax=ax,
    )

    # Overlay mean markers and text annotations
    x_max = float(df_folds["Val RMSE"].max())
    ax.set_xlim(float(df_folds["Val RMSE"].min()) - 0.008, x_max + 0.022)
    for y_idx, m_name in enumerate(order):
        mu = float(stats.loc[m_name, "mean"])
        sd = float(stats.loc[m_name, "std"])
        ax.scatter([mu], [y_idx], marker="D", s=45, color="black", zorder=6, label="Média" if y_idx == 0 else None)
        ax.text(x_max + 0.003, y_idx, f"{mu:.4f} ± {sd:.4f}", va="center", ha="left", fontsize=9.0, fontweight="bold")

    ax.set_title(
        "Distribuição do RMSE nos 5 Folds de Validação Cruzada (Melhores Hiperparâmetros por Modelo)",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_xlabel("Val RMSE (5-fold CV estratificado por usuário)")
    ax.set_ylabel("")
    ax.legend(loc="lower left", frameon=True, ncol=2, title="Pontos individuais")

    plt.tight_layout()
    save_extra_fig(fig, "optimization", "cv_fold_boxplots")
    return df_folds


# =============================================================================
# 5. Coordenadas Paralelas (Parallel Coordinates — MF e PPCA Grid CV)
# =============================================================================
def _draw_parallel_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    cols: list[str],
    col_labels: list[str],
    color_col: str,
    title: str,
    cbar_label: str,
) -> None:
    """Render a clean, multi-axis parallel coordinates plot using pure Matplotlib."""
    n_axes = len(cols)
    x_coords = np.arange(n_axes, dtype=np.float64)

    # Normalize each column to [0, 1] while retaining real tick labels
    norm_data = np.zeros((len(df), n_axes), dtype=np.float64)
    col_ticks: list[tuple[list[float], list[str]]] = []

    for j, c in enumerate(cols):
        vals = df[c].to_numpy(dtype=np.float64)
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        span = vmax - vmin if vmax > vmin else 1.0
        norm_data[:, j] = (vals - vmin) / span

        uniq = np.unique(vals)
        if len(uniq) <= 6:
            t_pos = [(u - vmin) / span for u in uniq]
            t_lbl = [f"{int(u)}" if float(u).is_integer() else f"{u:.2g}" for u in uniq]
        else:
            ticks_raw = np.linspace(vmin, vmax, 5)
            t_pos = [(u - vmin) / span for u in ticks_raw]
            t_lbl = [f"{u:.3f}" for u in ticks_raw]
        col_ticks.append((t_pos, t_lbl))

    c_vals = df[color_col].to_numpy(dtype=np.float64)
    cmap = plt.get_cmap("viridis_r")
    norm_c = mcolors.Normalize(vmin=float(c_vals.min()), vmax=float(c_vals.max()))

    # Draw worse lines first so best lines sit cleanly on top
    draw_order = np.argsort(-c_vals)
    best_idx = int(np.argmin(c_vals))

    for idx in draw_order:
        lw = 3.0 if idx == best_idx else 1.5
        alpha = 0.98 if idx == best_idx else 0.65
        color = "#d62728" if idx == best_idx else cmap(norm_c(c_vals[idx]))
        ax.plot(x_coords, norm_data[idx], color=color, linewidth=lw, alpha=alpha, zorder=5 if idx == best_idx else 2)

    # Vertical axes + ticks
    for j in range(n_axes):
        ax.axvline(x_coords[j], color="#444444", linewidth=1.2, zorder=3)
        t_pos, t_lbl = col_ticks[j]
        for tp, tl in zip(t_pos, t_lbl):
            ax.plot([x_coords[j] - 0.03, x_coords[j] + 0.03], [tp, tp], color="#444444", linewidth=1.0, zorder=4)
            offset_x = 0.055 if j < n_axes - 1 else -0.055
            ha = "left" if j < n_axes - 1 else "right"
            ax.text(
                x_coords[j] + offset_x,
                tp,
                tl,
                va="center",
                ha=ha,
                fontsize=8.2,
                bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 0.8},
                zorder=6,
            )

    ax.set_xticks(x_coords)
    ax.set_xticklabels(col_labels, fontweight="bold")
    ax.set_yticks([])
    ax.set_ylim(-0.07, 1.07)
    ax.set_xlim(-0.18, n_axes - 0.82)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.grid(False)
    ax.set_title(title, fontweight="bold", pad=10)

    sm = ScalarMappable(cmap=cmap, norm=norm_c)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.04, pad=0.04)
    cbar.set_label(cbar_label, fontsize=9.0)


def plot_parallel_coordinates() -> None:
    """Plot Parallel Coordinates for MF and PPCA hyperparameter CV grids."""
    mf_df = pd.read_csv(TAB_DIR / "etapa1_mf_cv.csv").copy()
    mf_df["use_biases_num"] = mf_df["use_biases"].astype(int)

    ppca_df = pd.read_csv(TAB_DIR / "etapa2_ppca_cv.csv").copy()

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
    _draw_parallel_panel(
        axes[0],
        mf_df,
        cols=["use_biases_num", "k", "reg_z", "val_rmse_mean"],
        col_labels=["Vieses\n(0=Não, 1=Sim)", "Dim. Latente\n($k$)", r"Reg. Latente" + "\n" + r"($\lambda_z$)", "Val RMSE\n(5-fold)"],
        color_col="val_rmse_mean",
        title="(a) Fatoração de Matrizes — Espaço de Hiperparâmetros\n(linha vermelha = ótimo CV)",
        cbar_label="Val RMSE",
    )
    _draw_parallel_panel(
        axes[1],
        ppca_df,
        cols=["k", "sigma2", "val_rmse_mean", "val_nll_mean"],
        col_labels=["Dim. Latente\n($k$)", r"Ruído" + "\n" + r"($\sigma^2$)", "Val RMSE\n(5-fold)", "Val NLL\n(5-fold)"],
        color_col="val_rmse_mean",
        title="(b) PPCA (EM) — Trade-off Hiperparâmetros vs. RMSE e NLL\n(linha vermelha = ótimo RMSE)",
        cbar_label="Val RMSE",
    )

    fig.suptitle(
        "Coordenadas Paralelas — Exploração Simultânea de Hiperparâmetros e Erros de Validação",
        fontsize=13.2,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    save_extra_fig(fig, "optimization", "parallel_coordinates")


# =============================================================================
# Treino completo (80%) dos modelos finais para as visualizações de avaliação (6, 7, 8)
# =============================================================================
def fit_final_models(
    train_df: pd.DataFrame,
    n_users: int,
    n_items: int,
) -> dict[str, Any]:
    """Refit the optimal CV configurations on full train_df with SEED=42."""
    specs: list[tuple[str, Any]] = [
        ("Baseline Aditiva", BaselineModel(user_reg=5.0, item_reg=3.0, n_epochs=30, n_users=n_users, n_items=n_items)),
        ("PCA Imputado", ImputedPCA(n_components=10, random_state=SEED, n_users=n_users, n_items=n_items)),
        ("MF (com vieses)", TorchMatrixFactorization(n_factors=40, n_epochs=30, learning_rate=0.008, reg=0.1, bias_reg=0.05, use_biases=True, batch_size=2048, device=DEVICE, n_users=n_users, n_items=n_items)),
        ("MF (sem vieses)", TorchMatrixFactorization(n_factors=40, n_epochs=30, learning_rate=0.008, reg=0.1, use_biases=False, batch_size=2048, device=DEVICE, n_users=n_users, n_items=n_items)),
        ("MF-IPW (γ=0.25)", IPWMatrixFactorization(gamma=0.25, propensity_mode="item", clip_min=0.01, n_factors=40, n_epochs=30, learning_rate=0.008, reg=0.1, bias_reg=0.05, use_biases=True, batch_size=2048, device=DEVICE, n_users=n_users, n_items=n_items)),
        ("PPCA (EM)", PPCA(n_factors=20, n_epochs=80, sigma2=2.0, n_users=n_users, n_items=n_items)),
        ("VAE Linear", VAE(n_factors=20, n_epochs=500, sigma2=2.0, beta=1.0, hidden_dim=None, learning_rate=1e-2, device=DEVICE, n_users=n_users, n_items=n_items)),
        ("VAE Não Linear", VAE(n_factors=20, n_epochs=500, sigma2=2.0, beta=1.0, hidden_dim=64, learning_rate=1e-2, device=DEVICE, n_users=n_users, n_items=n_items)),
    ]

    fitted: dict[str, Any] = {}
    for name, model in specs:
        set_seed(SEED)
        model.fit(train_df)
        fitted[name] = model
    return fitted


# =============================================================================
# 6. Métricas de ranking em função de K (K = 1, 5, 10, 20, 50)
# =============================================================================
def plot_ranking_at_k(
    models: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_users: int,
    n_items: int,
) -> pd.DataFrame:
    """Evaluate Precision@K, NDCG@K, Hit-Rate@K, and Coverage@K for K in {1, 5, 10, 20, 50}."""
    ks = [1, 5, 10, 20, 50]
    rows = []
    for m_name, model in models.items():
        for k in ks:
            r = evaluate_ranking_top_k(model, train_df, test_df, n_users, n_items, k=k)
            rows.append(
                {
                    "Modelo": m_name,
                    "K": k,
                    "Precision@K": r[f"precision@{k}"],
                    "NDCG@K": r[f"ndcg@{k}"],
                    "Hit-Rate@K": r[f"hit_rate@{k}"],
                    "Coverage@K": r[f"coverage@{k}"],
                }
            )
    df_rk = pd.DataFrame(rows)
    save_table(df_rk, "ranking_at_k")

    palette = {
        "MF (sem vieses)": "#d62728",
        "MF (com vieses)": "#1f77b4",
        "Baseline Aditiva": "#2ca02c",
        "MF-IPW (γ=0.25)": "#ff7f0e",
        "VAE Linear": "#9467bd",
        "VAE Não Linear": "#8c564b",
        "PPCA (EM)": "#17becf",
        "PCA Imputado": "#7f7f7f",
    }
    markers = {
        "MF (sem vieses)": "o",
        "MF (com vieses)": "s",
        "Baseline Aditiva": "^",
        "MF-IPW (γ=0.25)": "D",
        "VAE Linear": "v",
        "VAE Não Linear": "P",
        "PPCA (EM)": "X",
        "PCA Imputado": "*",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    metrics_cfg = [
        ("Precision@K", "(a) Precision@K"),
        ("NDCG@K", "(b) NDCG@K"),
        ("Hit-Rate@K", "(c) Hit-Rate@K"),
        ("Coverage@K", "(d) Cobertura do Catálogo (Coverage@K)"),
    ]

    for ax, (col, title) in zip(axes.flat, metrics_cfg):
        for m_name in palette:
            sub = df_rk[df_rk["Modelo"] == m_name].sort_values("K")
            lw = 2.4 if m_name.startswith("MF") or m_name == "Baseline Aditiva" else 1.5
            ls = "-" if m_name.startswith("MF") or m_name == "Baseline Aditiva" else "--"
            ax.plot(
                sub["K"],
                sub[col],
                label=m_name,
                color=palette[m_name],
                marker=markers[m_name],
                linewidth=lw,
                linestyle=ls,
                markersize=6.5,
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Tamanho da lista ($K$)")
        ax.set_ylabel(col)
        ax.set_xticks(ks)
        if col == "Coverage@K":
            ax.set_ylim(-0.02, 1.02)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4, frameon=True)
    fig.suptitle(
        "Métricas de Ranking e Cobertura em Função do Tamanho da Lista ($K \\in \\{1, 5, 10, 20, 50\\}$)",
        fontsize=13.5,
        fontweight="bold",
        y=1.04,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    save_extra_fig(fig, "evaluation", "ranking_at_k")
    return df_rk


# =============================================================================
# 7. Distribuição dos resíduos (Real - Previsto no conjunto de teste)
# =============================================================================
def plot_residual_distribution(
    models: dict[str, Any],
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    """Plot residual density (real - pred) and mean residual conditioned on true rating."""
    u_t = test_df["user_id"].to_numpy(dtype=np.intp)
    i_t = test_df["item_id"].to_numpy(dtype=np.intp)
    r_t = test_df["rating"].to_numpy(dtype=np.float64)

    selected = [
        ("Baseline Aditiva", "#2ca02c", "--"),
        ("MF (com vieses)", "#1f77b4", "-"),
        ("MF-IPW (γ=0.25)", "#ff7f0e", "-."),
        ("PPCA (EM)", "#17becf", "-"),
        ("VAE Linear", "#9467bd", "--"),
        ("VAE Não Linear", "#d62728", ":"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    summary_rows = []
    rating_levels = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    for m_name, color, ls in selected:
        preds = clip_ratings(models[m_name].predict(u_t, i_t))
        res = r_t - preds  # > 0: subestimação; < 0: superestimação
        mu = float(np.mean(res))
        sd = float(np.std(res))
        sk = float(skew(res))
        summary_rows.append(
            {
                "Modelo": m_name,
                "Media Residuo (Bias)": mu,
                "DP Residuo": sd,
                "Assimetria (Skewness)": sk,
                "Frac Superestimacao (e<0)": float(np.mean(res < 0)),
            }
        )

        sns.kdeplot(
            res,
            ax=axes[0],
            color=color,
            linestyle=ls,
            linewidth=2.0,
            label=f"{m_name} ($\\mu$={mu:+.3f}, skew={sk:+.2f})",
        )

        means_by_r = [float(np.mean(res[r_t == rv])) for rv in rating_levels]
        ses_by_r = [float(np.std(res[r_t == rv], ddof=1) / np.sqrt(np.sum(r_t == rv))) for rv in rating_levels]
        axes[1].errorbar(
            rating_levels,
            means_by_r,
            yerr=np.array(ses_by_r) * 1.96,
            marker="o",
            capsize=3,
            color=color,
            linestyle=ls,
            linewidth=1.9,
            label=m_name,
        )

    axes[0].axvline(0.0, color="black", linestyle="--", linewidth=1.2)
    axes[0].set_xlim(-3.5, 3.0)
    axes[0].set_title("(a) Densidade dos Resíduos ($e_{ui} = r_{ui} - \\hat{r}_{ui}$)")
    axes[0].set_xlabel("Resíduo ($e < 0$: superestimação  |  $e > 0$: subestimação)")
    axes[0].set_ylabel("Densidade (KDE)")
    axes[0].legend(loc="upper left", fontsize=8.1, frameon=True)

    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.2)
    axes[1].set_xticks([1, 2, 3, 4, 5])
    axes[1].set_title("(b) Viés Condicional por Nota Real (IC 95% da Média)")
    axes[1].set_xlabel("Nota real observada ($r_{ui}$)")
    axes[1].set_ylabel(r"Resíduo médio $\mathbb{E}[r_{ui} - \hat{r}_{ui} \mid r_{ui}]$")
    axes[1].legend(loc="upper left", fontsize=8.3, frameon=True)

    fig.suptitle(
        "Diagnóstico de Resíduos no Conjunto de Teste (Superestimação, Subestimação e Assimetria)",
        fontsize=13.0,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    save_extra_fig(fig, "evaluation", "residual_distribution")

    res_df = pd.DataFrame(summary_rows)
    save_table(res_df, "residual_summary")
    return res_df


# =============================================================================
# 8. Curva de Lorenz e Índice de Gini (Concentração das Recomendações Top-10)
# =============================================================================
def compute_lorenz_and_gini(counts: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Compute Lorenz curve (x, y) and Gini coefficient for item recommendation exposure."""
    c = np.sort(np.asarray(counts, dtype=np.float64))
    n = len(c)
    total = float(c.sum())
    cum_share = np.concatenate([[0.0], np.cumsum(c) / total])
    pop_share = np.linspace(0.0, 1.0, n + 1)
    # Exact discrete Gini formula
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = float(np.sum((2.0 * idx - n - 1.0) * c) / (n * total))
    return pop_share, cum_share, gini


def plot_lorenz_gini(
    models: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_users: int,
    n_items: int,
) -> pd.DataFrame:
    """Plot Lorenz curves and Gini indices of Top-10 exposure across models (focus on MF vs MF-IPW)."""
    selected = [
        ("Baseline Aditiva", "#2ca02c", ":"),
        ("MF (com vieses)", "#1f77b4", "-"),
        ("MF-IPW (γ=0.25)", "#ff7f0e", "-"),
        ("MF (sem vieses)", "#d62728", "--"),
        ("PPCA (EM)", "#17becf", "-."),
        ("VAE Linear", "#9467bd", "-."),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    summary_rows = []

    axes[0].plot([0, 100], [0, 100], color="black", linestyle="--", linewidth=1.2, label="Igualdade perfeita (Gini = 0.000)")
    axins = axes[0].inset_axes([0.10, 0.14, 0.44, 0.40])

    for m_name, color, ls in selected:
        rk = evaluate_ranking_top_k(models[m_name], train_df, test_df, n_users, n_items, k=10)
        topk = rk["topk_items"].ravel()
        counts = np.bincount(topk, minlength=n_items).astype(np.float64)
        x, y, gini = compute_lorenz_and_gini(counts)

        # Share of all recommendations captured by the top 1% most recommended movies (~17 movies)
        top1_n = max(1, int(round(0.01 * n_items)))
        top1_share = float(np.sort(counts)[-top1_n:].sum() / counts.sum())
        top5_n = max(1, int(round(0.05 * n_items)))
        top5_share = float(np.sort(counts)[-top5_n:].sum() / counts.sum())

        lw = 2.5 if m_name in ("MF (com vieses)", "MF-IPW (γ=0.25)", "MF (sem vieses)") else 1.7
        axes[0].plot(x * 100, y * 100, label=f"{m_name} (Gini = {gini:.3f})", color=color, linestyle=ls, linewidth=lw)
        axins.plot(x * 100, y * 100, color=color, linestyle=ls, linewidth=lw)

        summary_rows.append(
            {
                "Modelo": m_name,
                "Gini (Top-10)": gini,
                "Coverage@10 (%)": rk["coverage@10"] * 100.0,
                "Exposicao Top-1% Filmes (%)": top1_share * 100.0,
                "Exposicao Top-5% Filmes (%)": top5_share * 100.0,
                "Pop. Media Recomendada": rk["mean_rec_pop@10"],
            }
        )

    axins.set_xlim(90, 100)
    axins.set_ylim(0, 100)
    axins.set_title("Zoom: Top-10% filmes", fontsize=8.5, fontweight="bold")
    axins.tick_params(labelsize=7.5)
    axins.grid(True, alpha=0.5)
    axes[0].indicate_inset_zoom(axins, edgecolor="#666666", alpha=0.6)

    axes[0].set_title("(a) Curva de Lorenz — Concentração das Recomendações Top-10")
    axes[0].set_xlabel("% acumulada de filmes do catálogo (menos → mais recomendados)")
    axes[0].set_ylabel("% acumulada de recomendações Top-10")
    axes[0].set_xlim(0, 100)
    axes[0].set_ylim(0, 100)
    axes[0].legend(loc="upper left", fontsize=8.1, frameon=True)

    df_gini = pd.DataFrame(summary_rows).sort_values("Gini (Top-10)", ascending=True)
    save_table(df_gini, "lorenz_gini_summary")

    y_pos = np.arange(len(df_gini))
    h = 0.36
    axes[1].barh(
        y_pos - h / 2,
        df_gini["Gini (Top-10)"] * 100.0,
        height=h,
        color="#4c72b0",
        label="Índice de Gini (×100)",
    )
    axes[1].barh(
        y_pos + h / 2,
        df_gini["Exposicao Top-1% Filmes (%)"],
        height=h,
        color="#dd8452",
        label="Exposição nos Top-1% filmes (%)",
    )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(df_gini["Modelo"])
    axes[1].set_xlim(0, 114)
    axes[1].set_title("(b) Índice de Gini e Concentração no Top-1% do Catálogo")
    axes[1].set_xlabel("Percentual (%) — menor indica maior equidade de exposição")
    for idx_y, (_, r) in enumerate(df_gini.iterrows()):
        axes[1].text(r["Gini (Top-10)"] * 100 + 1.0, idx_y - h / 2, f"{r['Gini (Top-10)']:.3f}", va="center", fontsize=8.3)
        axes[1].text(r["Exposicao Top-1% Filmes (%)"] + 1.0, idx_y + h / 2, f"{r['Exposicao Top-1% Filmes (%)']:.1f}%", va="center", fontsize=8.3)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.6, frameon=True)

    fig.suptitle(
        "Análise de Concentração de Exposição — Curva de Lorenz e Índice de Gini (Top-10)",
        fontsize=13.0,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    save_extra_fig(fig, "evaluation", "lorenz_gini")
    return df_gini


def generate_all_extra_visualizations() -> None:
    """Generate all 8 extra static figures and accompanying diagnostic tables."""
    print(f"Gerando 8 visualizações extras | SEED={SEED} | DEVICE={DEVICE}")
    train_df, test_df, cv_folds, n_users, n_items = load_ratings_and_splits(seed=SEED)
    fold_train, fold_val = cv_folds[0]

    print("[1/8] Curvas de treinamento vs. validação (Fold 1)...")
    plot_training_validation_curves(fold_train, fold_val, n_users, n_items)

    print("[2/8] Decomposição da função de perda do VAE...")
    plot_vae_loss_decomposition(fold_train, n_users, n_items)

    print("[3/8] Convergência do PPCA (Log-verossimilhança EM)...")
    plot_ppca_convergence(fold_train, fold_val, n_users, n_items)

    print("[4/8] Boxplot dos 5 folds de validação cruzada...")
    plot_cv_fold_boxplots(cv_folds, n_users, n_items)

    print("[5/8] Coordenadas paralelas (MF e PPCA Grid CV)...")
    plot_parallel_coordinates()

    print("Treinando modelos finais no conjunto de treino completo (80%)...")
    final_models = fit_final_models(train_df, n_users, n_items)

    print("[6/8] Métricas de ranking em função de K (1, 5, 10, 20, 50)...")
    plot_ranking_at_k(final_models, train_df, test_df, n_users, n_items)

    print("[7/8] Distribuição dos resíduos no teste...")
    plot_residual_distribution(final_models, test_df)

    print("[8/8] Curva de Lorenz e Índice de Gini (Top-10)...")
    plot_lorenz_gini(final_models, train_df, test_df, n_users, n_items)

    print("Todas as 8 visualizações extras geradas em results/figures_extra/ (PNG 300 DPI + PDF)!")


if __name__ == "__main__":
    generate_all_extra_visualizations()
