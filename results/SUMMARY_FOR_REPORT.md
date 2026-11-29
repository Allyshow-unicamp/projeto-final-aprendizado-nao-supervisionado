# Resumo Executivo para o Relatório Final — MC847 (UNICAMP)

- **Semente aleatória:** `42`
- **Hardware utilizado:** `cuda` (NVIDIA GeForce RTX 4070 Laptop GPU)
- **Split:** 80% treino (80,696 notas) / 20% teste (19,304 notas), estratificado por usuário (`split_ratings`).
- **Validação Cruzada:** 5 folds estratificados por usuário estritamente no treino.
- **Total de figuras geradas:** 18 (em `.png` 300 dpi e `.pdf` vetorial em `results/figures/`).
- **Total de tabelas geradas:** 16 (em `.csv`, `.md` e `.tex` em `results/tables/`).

---

## Seção 1 — Problema, Dados e Protocolo (~1 página)

### Figuras mapeadas
- `results/figures/eda_ratings_sparsity.png` (OK)
- `results/figures/eda_metadata.png` (OK)

### Tabela: `eda_summary` (Markdown)

| Métrica | Valor |
| --- | --- |
| Total de avaliações | 100,000 |
| Usuários (n) | 943 |
| Filmes (m) | 1,682 |
| Densidade / Esparsidade | 6.30% / 93.70% |
| Nota média ± DP | 3.5299 ± 1.1257 |
| Mediana / Moda das notas | 4.0 / 4.0 |
| Avaliações/usuário (mín / med / máx) | 20 / 65 / 737 |
| Avaliações/filme (mín / med / máx) | 1 / 27 / 583 |
| Correlação r(log pop, nota média) | 0.5157 |
| Usuários com >=1 item relevante (r>=4) no teste | 929 / 943 (98.5%) |

<details><summary>LaTeX (eda_summary.tex)</summary>

```latex
\begin{tabular}{lr}
\toprule
Métrica & Valor \\
\midrule
Total de avaliações & 100,000 \\
Usuários (n) & 943 \\
Filmes (m) & 1,682 \\
Densidade / Esparsidade & 6.30\% / 93.70\% \\
Nota média ± DP & 3.5299 ± 1.1257 \\
Mediana / Moda das notas & 4.0 / 4.0 \\
Avaliações/usuário (mín / med / máx) & 20 / 65 / 737 \\
Avaliações/filme (mín / med / máx) & 1 / 27 / 583 \\
Correlação r(log pop, nota média) & 0.5157 \\
Usuários com >=1 item relevante (r>=4) no teste & 929 / 943 (98.5\%) \\
\bottomrule
\end{tabular}
```
</details>

---

## Seção 2 — Modelos e Suposições (2 a 3 páginas)

### Figuras mapeadas
- `results/figures/etapa1_baseline_biases.png` (OK)
- `results/figures/etapa1_pca_curve.png` (OK)

---

## Seção 3 — Resultados das Etapas 1 e 2 (3 a 4 páginas)

### Figuras mapeadas
- `results/figures/etapa1_mf_cv.png` (OK)
- `results/figures/etapa1_rmse_vs_ranking.png` (OK)
- `results/figures/etapa2_ppca_cv.png` (OK)
- `results/figures/vae_convergence.png` (OK)
- `results/figures/vae_sensitivity.png` (OK)
- `results/figures/etapas12_summary.png` (OK)

### Tabela: `etapa1_results` (Markdown)

| Modelo | Hiperparâmetros (CV) | Val RMSE (5-fold) | Test RMSE (IC 95%) | Test MAE (IC 95%) | Precision@10 | Hit-Rate@10 | NDCG@10 | Coverage@10 | Tempo Treino (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline Aditiva | lambda_u=5, lambda_i=3 | 0.9433 ± 0.0047 | 0.9355 [0.9259, 0.9450] | 0.7387 [0.7311, 0.7468] | 0.0609 | 0.3466 | 0.0618 | 0.018 | 0.0140 |
| PCA com Imputação | k=10 | 0.9913 ± 0.0044 | 0.9735 [0.9633, 0.9832] | 0.7697 [0.7615, 0.7781] | 0.0025 | 0.0205 | 0.0044 | 0.017 | 0.2740 |
| MF (com vieses) | k=40, lz=0.1, lb=0.05 | 0.9281 ± 0.0048 | 0.9123 [0.9031, 0.9220] | 0.7190 [0.7115, 0.7270] | 0.0617 | 0.3671 | 0.0657 | 0.058 | 2.1070 |
| MF (sem vieses) | k=40, lz=0.1, no bias | 0.9518 ± 0.0051 | 0.9283 [0.9190, 0.9384] | 0.7354 [0.7276, 0.7438] | 0.0833 | 0.4295 | 0.0978 | 0.384 | 1.6580 |

<details><summary>LaTeX (etapa1_results.tex)</summary>

```latex
\begin{tabular}{lrrrrrrrrr}
\toprule
Modelo & Hiperparâmetros (CV) & Val RMSE (5-fold) & Test RMSE (IC 95\%) & Test MAE (IC 95\%) & Precision@10 & Hit-Rate@10 & NDCG@10 & Coverage@10 & Tempo Treino (s) \\
\midrule
Baseline Aditiva & lambda\_u=5, lambda\_i=3 & 0.9433 ± 0.0047 & 0.9355 [0.9259, 0.9450] & 0.7387 [0.7311, 0.7468] & 0.0609 & 0.3466 & 0.0618 & 0.018 & 0.0140 \\
PCA com Imputação & k=10 & 0.9913 ± 0.0044 & 0.9735 [0.9633, 0.9832] & 0.7697 [0.7615, 0.7781] & 0.0025 & 0.0205 & 0.0044 & 0.017 & 0.2740 \\
MF (com vieses) & k=40, lz=0.1, lb=0.05 & 0.9281 ± 0.0048 & 0.9123 [0.9031, 0.9220] & 0.7190 [0.7115, 0.7270] & 0.0617 & 0.3671 & 0.0657 & 0.058 & 2.1070 \\
MF (sem vieses) & k=40, lz=0.1, no bias & 0.9518 ± 0.0051 & 0.9283 [0.9190, 0.9384] & 0.7354 [0.7276, 0.7438] & 0.0833 & 0.4295 & 0.0978 & 0.384 & 1.6580 \\
\bottomrule
\end{tabular}
```
</details>

### Tabela: `all_models_results` (Markdown)

| Modelo | Configuração (CV) | RMSE Teste (IC 95%) | MAE Teste (IC 95%) | NLL Teste (IC 95%) | Precision@10 (IC 95%) | Hit-Rate@10 (IC 95%) | NDCG@10 (IC 95%) | Coverage@10 | Pop. Média Top-10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline Aditiva | lambda_u=5, lambda_i=3 | 0.9355 [0.9259, 0.9450] | 0.7387 [0.7311, 0.7468] | — | 0.0609 [0.0544, 0.0675] | 0.3466 [0.3175, 0.3767] | 0.0618 [0.0550, 0.0688] | 0.0178 | 143.2000 |
| PCA com Imputação | k=10 | 0.9735 [0.9633, 0.9832] | 0.7697 [0.7615, 0.7781] | — | 0.0025 [0.0013, 0.0037] | 0.0205 [0.0118, 0.0291] | 0.0044 [0.0023, 0.0066] | 0.0166 | 2.6000 |
| MF (com vieses) | k=40, lz=0.1, lb=0.05 | 0.9123 [0.9031, 0.9220] | 0.7190 [0.7115, 0.7270] | — | 0.0617 [0.0558, 0.0686] | 0.3671 [0.3380, 0.3983] | 0.0657 [0.0589, 0.0732] | 0.0583 | 136.9000 |
| MF (sem vieses) | k=40, lz=0.1, no bias | 0.9283 [0.9190, 0.9384] | 0.7354 [0.7276, 0.7438] | — | 0.0833 [0.0755, 0.0916] | 0.4295 [0.4004, 0.4629] | 0.0978 [0.0885, 0.1073] | 0.3841 | 145.9000 |
| PPCA (EM) | k=20, sigma2=2.0 | 0.9195 [0.9096, 0.9297] | 0.7193 [0.7116, 0.7276] | 1.4941 [1.4898, 1.4986] | 0.0014 [0.0008, 0.0022] | 0.0140 [0.0075, 0.0215] | 0.0014 [0.0006, 0.0023] | 0.1136 | 3.0000 |
| PPCA (EM, ótimo NLL) | k=2, sigma2=1.0 | 0.9295 [0.9195, 0.9397] | 0.7252 [0.7171, 0.7332] | 1.3603 [1.3498, 1.3728] | 0.0003 [0.0000, 0.0008] | 0.0032 [0.0000, 0.0075] | 0.0002 [0.0000, 0.0005] | 0.0369 | 2.8000 |
| VAE Linear | k=20, sigma2=2.0, beta=1.0 | 0.9317 [0.9219, 0.9414] | 0.7310 [0.7233, 0.7390] | 1.5002 [1.4960, 1.5044] | 0.0018 [0.0009, 0.0028] | 0.0161 [0.0086, 0.0237] | 0.0016 [0.0008, 0.0025] | 0.1088 | 2.8000 |
| VAE Não Linear | k=20, s2=2.0, h=64, beta=1 | 0.9592 [0.9492, 0.9698] | 0.7485 [0.7408, 0.7575] | 1.5064 [1.5020, 1.5112] | 0.0015 [0.0008, 0.0024] | 0.0140 [0.0065, 0.0215] | 0.0013 [0.0006, 0.0021] | 0.1492 | 4.3000 |

<details><summary>LaTeX (all_models_results.tex)</summary>

```latex
\begin{tabular}{lrrrrrrrrr}
\toprule
Modelo & Configuração (CV) & RMSE Teste (IC 95\%) & MAE Teste (IC 95\%) & NLL Teste (IC 95\%) & Precision@10 (IC 95\%) & Hit-Rate@10 (IC 95\%) & NDCG@10 (IC 95\%) & Coverage@10 & Pop. Média Top-10 \\
\midrule
Baseline Aditiva & lambda\_u=5, lambda\_i=3 & 0.9355 [0.9259, 0.9450] & 0.7387 [0.7311, 0.7468] & — & 0.0609 [0.0544, 0.0675] & 0.3466 [0.3175, 0.3767] & 0.0618 [0.0550, 0.0688] & 0.0178 & 143.2000 \\
PCA com Imputação & k=10 & 0.9735 [0.9633, 0.9832] & 0.7697 [0.7615, 0.7781] & — & 0.0025 [0.0013, 0.0037] & 0.0205 [0.0118, 0.0291] & 0.0044 [0.0023, 0.0066] & 0.0166 & 2.6000 \\
MF (com vieses) & k=40, lz=0.1, lb=0.05 & 0.9123 [0.9031, 0.9220] & 0.7190 [0.7115, 0.7270] & — & 0.0617 [0.0558, 0.0686] & 0.3671 [0.3380, 0.3983] & 0.0657 [0.0589, 0.0732] & 0.0583 & 136.9000 \\
MF (sem vieses) & k=40, lz=0.1, no bias & 0.9283 [0.9190, 0.9384] & 0.7354 [0.7276, 0.7438] & — & 0.0833 [0.0755, 0.0916] & 0.4295 [0.4004, 0.4629] & 0.0978 [0.0885, 0.1073] & 0.3841 & 145.9000 \\
PPCA (EM) & k=20, sigma2=2.0 & 0.9195 [0.9096, 0.9297] & 0.7193 [0.7116, 0.7276] & 1.4941 [1.4898, 1.4986] & 0.0014 [0.0008, 0.0022] & 0.0140 [0.0075, 0.0215] & 0.0014 [0.0006, 0.0023] & 0.1136 & 3.0000 \\
PPCA (EM, ótimo NLL) & k=2, sigma2=1.0 & 0.9295 [0.9195, 0.9397] & 0.7252 [0.7171, 0.7332] & 1.3603 [1.3498, 1.3728] & 0.0003 [0.0000, 0.0008] & 0.0032 [0.0000, 0.0075] & 0.0002 [0.0000, 0.0005] & 0.0369 & 2.8000 \\
VAE Linear & k=20, sigma2=2.0, beta=1.0 & 0.9317 [0.9219, 0.9414] & 0.7310 [0.7233, 0.7390] & 1.5002 [1.4960, 1.5044] & 0.0018 [0.0009, 0.0028] & 0.0161 [0.0086, 0.0237] & 0.0016 [0.0008, 0.0025] & 0.1088 & 2.8000 \\
VAE Não Linear & k=20, s2=2.0, h=64, beta=1 & 0.9592 [0.9492, 0.9698] & 0.7485 [0.7408, 0.7575] & 1.5064 [1.5020, 1.5112] & 0.0015 [0.0008, 0.0024] & 0.0140 [0.0065, 0.0215] & 0.0013 [0.0006, 0.0021] & 0.1492 & 4.3000 \\
\bottomrule
\end{tabular}
```
</details>

### Tabela: `timing_comparison` (Markdown)

| Modelo | Backend | Treino (s) | Inferência Teste 20K (ms) | Inferência Matriz 1.58M (ms) |
| --- | --- | --- | --- | --- |
| MF (SGD Ref.) | Python CPU (20 ep) | 11.1967 | 0.9970 | 7.1080 |
| MF (SGD PyTorch) | PyTorch cuda (30 ep) | 2.1798 | 0.9660 | 3.7160 |
| PPCA (EM) | NumPy BLAS CPU (80 ep) | 1.6312 | 1.1500 | 3.1200 |
| VAE Linear (CPU) | PyTorch CPU (500 ep) | 2.5845 | 0.4820 | 1.4920 |
| VAE Não Linear (CPU) | PyTorch CPU (500 ep) | 3.0689 | 1.3700 | 1.6360 |
| VAE Linear (CUDA) | PyTorch CUDA (500 ep) | 1.2640 | 0.4240 | 1.8500 |
| VAE Não Linear (CUDA) | PyTorch CUDA (500 ep) | 0.9439 | 0.5240 | 1.9750 |

<details><summary>LaTeX (timing_comparison.tex)</summary>

```latex
\begin{tabular}{lrrrr}
\toprule
Modelo & Backend & Treino (s) & Inferência Teste 20K (ms) & Inferência Matriz 1.58M (ms) \\
\midrule
MF (SGD Ref.) & Python CPU (20 ep) & 11.1967 & 0.9970 & 7.1080 \\
MF (SGD PyTorch) & PyTorch cuda (30 ep) & 2.1798 & 0.9660 & 3.7160 \\
PPCA (EM) & NumPy BLAS CPU (80 ep) & 1.6312 & 1.1500 & 3.1200 \\
VAE Linear (CPU) & PyTorch CPU (500 ep) & 2.5845 & 0.4820 & 1.4920 \\
VAE Não Linear (CPU) & PyTorch CPU (500 ep) & 3.0689 & 1.3700 & 1.6360 \\
VAE Linear (CUDA) & PyTorch CUDA (500 ep) & 1.2640 & 0.4240 & 1.8500 \\
VAE Não Linear (CUDA) & PyTorch CUDA (500 ep) & 0.9439 & 0.5240 & 1.9750 \\
\bottomrule
\end{tabular}
```
</details>

---

## Seção 4 — Análise dos Espaços Latentes (2 a 3 páginas)

### Figuras mapeadas
- `results/figures/latent_users_pca.png` (OK)
- `results/figures/latent_users_tsne.png` (OK)
- `results/figures/latent_items_pca.png` (OK)
- `results/figures/latent_items_tsne.png` (OK)
- `results/figures/latent_probing.png` (OK)
- `results/figures/space_similarity.png` (OK)

### Tabela: `latent_probing` (Markdown)

| entity | target | metric | model | mean | std |
| --- | --- | --- | --- | --- | --- |
| Usuário | Idade (anos) | R2 (Ridge) | PCA Imputado | 0.0515 | 0.0158 |
| Usuário | Atividade log(1+n) | R2 (Ridge) | PCA Imputado | -0.0149 | 0.0129 |
| Usuário | Gênero (M/F) | ROC-AUC (LogReg) | PCA Imputado | 0.6413 | 0.0329 |
| Usuário | Ocupação (OvR macro) | ROC-AUC (LogReg) | PCA Imputado | 0.5632 | 0.0250 |
| Filme | Ano de lançamento | R2 (Ridge) | PCA Imputado | 0.1156 | 0.0354 |
| Filme | Popularidade log(1+n) | R2 (Ridge) | PCA Imputado | 0.6135 | 0.0267 |
| Filme | Gêneros (média 18 válidos) | ROC-AUC (LogReg) | PCA Imputado | 0.6951 | 0.0615 |
| Usuário | Idade (anos) | R2 (Ridge) | MF (c/ vieses) | 0.0268 | 0.0108 |
| Usuário | Atividade log(1+n) | R2 (Ridge) | MF (c/ vieses) | -0.0087 | 0.0098 |
| Usuário | Gênero (M/F) | ROC-AUC (LogReg) | MF (c/ vieses) | 0.5714 | 0.0446 |
| Usuário | Ocupação (OvR macro) | ROC-AUC (LogReg) | MF (c/ vieses) | 0.5347 | 0.0216 |
| Filme | Ano de lançamento | R2 (Ridge) | MF (c/ vieses) | 0.0484 | 0.0119 |
| Filme | Popularidade log(1+n) | R2 (Ridge) | MF (c/ vieses) | 0.0081 | 0.0048 |
| Filme | Gêneros (média 18 válidos) | ROC-AUC (LogReg) | MF (c/ vieses) | 0.5852 | 0.0499 |
| Usuário | Idade (anos) | R2 (Ridge) | PPCA | 0.0935 | 0.0216 |
| Usuário | Atividade log(1+n) | R2 (Ridge) | PPCA | 0.0072 | 0.0070 |
| Usuário | Gênero (M/F) | ROC-AUC (LogReg) | PPCA | 0.6847 | 0.0285 |
| Usuário | Ocupação (OvR macro) | ROC-AUC (LogReg) | PPCA | 0.5698 | 0.0355 |
| Filme | Ano de lançamento | R2 (Ridge) | PPCA | 0.1719 | 0.0190 |
| Filme | Popularidade log(1+n) | R2 (Ridge) | PPCA | 0.1303 | 0.0311 |
| Filme | Gêneros (média 18 válidos) | ROC-AUC (LogReg) | PPCA | 0.6738 | 0.0721 |
| Usuário | Idade (anos) | R2 (Ridge) | VAE Linear | 0.0654 | 0.0237 |
| Usuário | Atividade log(1+n) | R2 (Ridge) | VAE Linear | -0.0003 | 0.0140 |
| Usuário | Gênero (M/F) | ROC-AUC (LogReg) | VAE Linear | 0.6667 | 0.0311 |
| Usuário | Ocupação (OvR macro) | ROC-AUC (LogReg) | VAE Linear | 0.5477 | 0.0252 |
| Filme | Ano de lançamento | R2 (Ridge) | VAE Linear | 0.1677 | 0.0127 |
| Filme | Popularidade log(1+n) | R2 (Ridge) | VAE Linear | 0.1819 | 0.0227 |
| Filme | Gêneros (média 18 válidos) | ROC-AUC (LogReg) | VAE Linear | 0.6483 | 0.0911 |

<details><summary>LaTeX (latent_probing.tex)</summary>

```latex
\begin{tabular}{lrrrrr}
\toprule
entity & target & metric & model & mean & std \\
\midrule
Usuário & Idade (anos) & R2 (Ridge) & PCA Imputado & 0.0515 & 0.0158 \\
Usuário & Atividade log(1+n) & R2 (Ridge) & PCA Imputado & -0.0149 & 0.0129 \\
Usuário & Gênero (M/F) & ROC-AUC (LogReg) & PCA Imputado & 0.6413 & 0.0329 \\
Usuário & Ocupação (OvR macro) & ROC-AUC (LogReg) & PCA Imputado & 0.5632 & 0.0250 \\
Filme & Ano de lançamento & R2 (Ridge) & PCA Imputado & 0.1156 & 0.0354 \\
Filme & Popularidade log(1+n) & R2 (Ridge) & PCA Imputado & 0.6135 & 0.0267 \\
Filme & Gêneros (média 18 válidos) & ROC-AUC (LogReg) & PCA Imputado & 0.6951 & 0.0615 \\
Usuário & Idade (anos) & R2 (Ridge) & MF (c/ vieses) & 0.0268 & 0.0108 \\
Usuário & Atividade log(1+n) & R2 (Ridge) & MF (c/ vieses) & -0.0087 & 0.0098 \\
Usuário & Gênero (M/F) & ROC-AUC (LogReg) & MF (c/ vieses) & 0.5714 & 0.0446 \\
Usuário & Ocupação (OvR macro) & ROC-AUC (LogReg) & MF (c/ vieses) & 0.5347 & 0.0216 \\
Filme & Ano de lançamento & R2 (Ridge) & MF (c/ vieses) & 0.0484 & 0.0119 \\
Filme & Popularidade log(1+n) & R2 (Ridge) & MF (c/ vieses) & 0.0081 & 0.0048 \\
Filme & Gêneros (média 18 válidos) & ROC-AUC (LogReg) & MF (c/ vieses) & 0.5852 & 0.0499 \\
Usuário & Idade (anos) & R2 (Ridge) & PPCA & 0.0935 & 0.0216 \\
Usuário & Atividade log(1+n) & R2 (Ridge) & PPCA & 0.0072 & 0.0070 \\
Usuário & Gênero (M/F) & ROC-AUC (LogReg) & PPCA & 0.6847 & 0.0285 \\
Usuário & Ocupação (OvR macro) & ROC-AUC (LogReg) & PPCA & 0.5698 & 0.0355 \\
Filme & Ano de lançamento & R2 (Ridge) & PPCA & 0.1719 & 0.0190 \\
Filme & Popularidade log(1+n) & R2 (Ridge) & PPCA & 0.1303 & 0.0311 \\
Filme & Gêneros (média 18 válidos) & ROC-AUC (LogReg) & PPCA & 0.6738 & 0.0721 \\
Usuário & Idade (anos) & R2 (Ridge) & VAE Linear & 0.0654 & 0.0237 \\
Usuário & Atividade log(1+n) & R2 (Ridge) & VAE Linear & -0.0003 & 0.0140 \\
Usuário & Gênero (M/F) & ROC-AUC (LogReg) & VAE Linear & 0.6667 & 0.0311 \\
Usuário & Ocupação (OvR macro) & ROC-AUC (LogReg) & VAE Linear & 0.5477 & 0.0252 \\
Filme & Ano de lançamento & R2 (Ridge) & VAE Linear & 0.1677 & 0.0127 \\
Filme & Popularidade log(1+n) & R2 (Ridge) & VAE Linear & 0.1819 & 0.0227 \\
Filme & Gêneros (média 18 válidos) & ROC-AUC (LogReg) & VAE Linear & 0.6483 & 0.0911 \\
\bottomrule
\end{tabular}
```
</details>

### Tabela: `space_similarity` (Markdown)

| Modelo A | Modelo B | Filmes Spearman (cosseno) | Filmes Pearson (cosseno) | Filmes Jaccard Top-10 | Usuários Spearman (cosseno) | Usuários Jaccard Top-10 |
| --- | --- | --- | --- | --- | --- | --- |
| PCA Imputado | MF (c/ vieses) | 0.1405 | 0.1443 | 0.0127 | 0.3110 | 0.0218 |
| PCA Imputado | PPCA | 0.2121 | 0.1980 | 0.0373 | 0.6186 | 0.0729 |
| PCA Imputado | VAE Linear | 0.2859 | 0.2778 | 0.0378 | 0.6419 | 0.0765 |
| MF (c/ vieses) | PPCA | 0.1729 | 0.1554 | 0.0143 | 0.3449 | 0.0207 |
| MF (c/ vieses) | VAE Linear | 0.1916 | 0.1949 | 0.0142 | 0.3412 | 0.0201 |
| PPCA | VAE Linear | 0.5697 | 0.5408 | 0.0875 | 0.8130 | 0.1598 |

<details><summary>LaTeX (space_similarity.tex)</summary>

```latex
\begin{tabular}{lrrrrrr}
\toprule
Modelo A & Modelo B & Filmes Spearman (cosseno) & Filmes Pearson (cosseno) & Filmes Jaccard Top-10 & Usuários Spearman (cosseno) & Usuários Jaccard Top-10 \\
\midrule
PCA Imputado & MF (c/ vieses) & 0.1405 & 0.1443 & 0.0127 & 0.3110 & 0.0218 \\
PCA Imputado & PPCA & 0.2121 & 0.1980 & 0.0373 & 0.6186 & 0.0729 \\
PCA Imputado & VAE Linear & 0.2859 & 0.2778 & 0.0378 & 0.6419 & 0.0765 \\
MF (c/ vieses) & PPCA & 0.1729 & 0.1554 & 0.0143 & 0.3449 & 0.0207 \\
MF (c/ vieses) & VAE Linear & 0.1916 & 0.1949 & 0.0142 & 0.3412 & 0.0201 \\
PPCA & VAE Linear & 0.5697 & 0.5408 & 0.0875 & 0.8130 & 0.1598 \\
\bottomrule
\end{tabular}
```
</details>

### Tabela: `latent_qualitative_neighbors` (Markdown)

| Filme Consulta | Modelo | Top-5 Vizinhos (Cosseno) |
| --- | --- | --- |
| Godfather, The (1972) | MF (c/ vieses) | Taxi Driver (1976); Psycho (1960); Rebecca (1940); Brazil (1985); Fargo (1996) |
| Godfather, The (1972) | PCA Imputado | Hard Eight (1996); L.A. Confidential (1997); Temptress Moon (Feng Yue) (1996); Hoop Dreams (1994); Godfather: Part II, The (1974) |
| Godfather, The (1972) | PPCA | Godfather: Part II, The (1974); 2001: A Space Odyssey (1968); GoodFellas (1990); High Noon (1952); Apocalypse Now (1979) |
| Godfather, The (1972) | VAE Linear | Godfather: Part II, The (1974); Platoon (1986); Get Shorty (1995); Pulp Fiction (1994); Birds, The (1963) |
| Scream (1996) | MF (c/ vieses) | Mostro, Il (1994); Unstrung Heroes (1995); Two Deaths (1995); Grass Harp, The (1995); C'est arrivé près de chez vous (1992) |
| Scream (1996) | PCA Imputado | Albino Alligator (1996); Leading Man, The (1996); Seven (Se7en) (1995); Donnie Brasco (1997); Cape Fear (1962) |
| Scream (1996) | PPCA | Nightmare on Elm Street, A (1984); Cape Fear (1991); Pump Up the Volume (1990); Batman (1989); Scream 2 (1997) |
| Scream (1996) | VAE Linear | Happy Gilmore (1996); From Dusk Till Dawn (1996); Ballad of Narayama, The (Narayama Bushiko) (1958); Winter Guest, The (1997); Cape Fear (1991) |
| Star Wars (1977) | MF (c/ vieses) | Empire Strikes Back, The (1980); Princess Bride, The (1987); Day the Sun Turned Cold, The (Tianguo niezi) (1994); Safe Passage (1994); From Dusk Till Dawn (1996) |
| Star Wars (1977) | PCA Imputado | Empire Strikes Back, The (1980); Return of the Jedi (1983); Flirt (1995); Raiders of the Lost Ark (1981); Temptress Moon (Feng Yue) (1996) |
| Star Wars (1977) | PPCA | Empire Strikes Back, The (1980); Star Trek: The Wrath of Khan (1982); Return of the Jedi (1983); Raiders of the Lost Ark (1981); Fish Called Wanda, A (1988) |
| Star Wars (1977) | VAE Linear | Empire Strikes Back, The (1980); Aliens (1986); Princess Bride, The (1987); Return of the Jedi (1983); Die Hard (1988) |
| Toy Story (1995) | MF (c/ vieses) | Fox and the Hound, The (1981); Until the End of the World (Bis ans Ende der Welt) (1991); It's a Wonderful Life (1946); Terminator 2: Judgment Day (1991); Shadow of Angels (Schatten der Engel) (1976) |
| Toy Story (1995) | PCA Imputado | Liar Liar (1997); Truth About Cats & Dogs, The (1996); Pyromaniac's Love Story, A (1995); Great Dictator, The (1940); Craft, The (1996) |
| Toy Story (1995) | PPCA | Scarlet Letter, The (1995); Cinderella (1950); Frighteners, The (1996); Abyss, The (1989); Return of the Pink Panther, The (1974) |
| Toy Story (1995) | VAE Linear | Bean (1997); Pollyanna (1960); City Slickers II: The Legend of Curly's Gold (1994); Second Jungle Book: Mowgli & Baloo, The (1997); City of Angels (1998) |

<details><summary>LaTeX (latent_qualitative_neighbors.tex)</summary>

```latex
\begin{tabular}{lrr}
\toprule
Filme Consulta & Modelo & Top-5 Vizinhos (Cosseno) \\
\midrule
Godfather, The (1972) & MF (c/ vieses) & Taxi Driver (1976); Psycho (1960); Rebecca (1940); Brazil (1985); Fargo (1996) \\
Godfather, The (1972) & PCA Imputado & Hard Eight (1996); L.A. Confidential (1997); Temptress Moon (Feng Yue) (1996); Hoop Dreams (1994); Godfather: Part II, The (1974) \\
Godfather, The (1972) & PPCA & Godfather: Part II, The (1974); 2001: A Space Odyssey (1968); GoodFellas (1990); High Noon (1952); Apocalypse Now (1979) \\
Godfather, The (1972) & VAE Linear & Godfather: Part II, The (1974); Platoon (1986); Get Shorty (1995); Pulp Fiction (1994); Birds, The (1963) \\
Scream (1996) & MF (c/ vieses) & Mostro, Il (1994); Unstrung Heroes (1995); Two Deaths (1995); Grass Harp, The (1995); C'est arrivé près de chez vous (1992) \\
Scream (1996) & PCA Imputado & Albino Alligator (1996); Leading Man, The (1996); Seven (Se7en) (1995); Donnie Brasco (1997); Cape Fear (1962) \\
Scream (1996) & PPCA & Nightmare on Elm Street, A (1984); Cape Fear (1991); Pump Up the Volume (1990); Batman (1989); Scream 2 (1997) \\
Scream (1996) & VAE Linear & Happy Gilmore (1996); From Dusk Till Dawn (1996); Ballad of Narayama, The (Narayama Bushiko) (1958); Winter Guest, The (1997); Cape Fear (1991) \\
Star Wars (1977) & MF (c/ vieses) & Empire Strikes Back, The (1980); Princess Bride, The (1987); Day the Sun Turned Cold, The (Tianguo niezi) (1994); Safe Passage (1994); From Dusk Till Dawn (1996) \\
Star Wars (1977) & PCA Imputado & Empire Strikes Back, The (1980); Return of the Jedi (1983); Flirt (1995); Raiders of the Lost Ark (1981); Temptress Moon (Feng Yue) (1996) \\
Star Wars (1977) & PPCA & Empire Strikes Back, The (1980); Star Trek: The Wrath of Khan (1982); Return of the Jedi (1983); Raiders of the Lost Ark (1981); Fish Called Wanda, A (1988) \\
Star Wars (1977) & VAE Linear & Empire Strikes Back, The (1980); Aliens (1986); Princess Bride, The (1987); Return of the Jedi (1983); Die Hard (1988) \\
Toy Story (1995) & MF (c/ vieses) & Fox and the Hound, The (1981); Until the End of the World (Bis ans Ende der Welt) (1991); It's a Wonderful Life (1946); Terminator 2: Judgment Day (1991); Shadow of Angels (Schatten der Engel) (1976) \\
Toy Story (1995) & PCA Imputado & Liar Liar (1997); Truth About Cats & Dogs, The (1996); Pyromaniac's Love Story, A (1995); Great Dictator, The (1940); Craft, The (1996) \\
Toy Story (1995) & PPCA & Scarlet Letter, The (1995); Cinderella (1950); Frighteners, The (1996); Abyss, The (1989); Return of the Pink Panther, The (1974) \\
Toy Story (1995) & VAE Linear & Bean (1997); Pollyanna (1960); City Slickers II: The Legend of Curly's Gold (1994); Second Jungle Book: Mowgli & Baloo, The (1997); City of Angels (1998) \\
\bottomrule
\end{tabular}
```
</details>

---

## Seção 5 — Projeto do Grupo: Etapa 3 (~3 páginas)

### Figuras mapeadas
- `results/figures/etapa3_ipw_cv.png` (OK)
- `results/figures/etapa3_ipw_stratified.png` (OK)

### Tabela: `etapa3_ipw_cv` (Markdown)

| propensity_mode | gamma | val_rmse_mean | val_rmse_std | val_mae_mean | val_mae_std | fit_time_mean | val_ips_rmse_mean | val_ips_rmse_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| item | 0.0000 | 0.9281 | 0.0048 | 0.7328 | 0.0031 | 1.7992 | 0.9774 | 0.0072 |
| item | 0.2500 | 0.9327 | 0.0050 | 0.7366 | 0.0031 | 1.7831 | 0.9756 | 0.0065 |
| item | 0.5000 | 0.9387 | 0.0049 | 0.7418 | 0.0030 | 1.8386 | 0.9786 | 0.0064 |
| item | 0.7500 | 0.9445 | 0.0045 | 0.7473 | 0.0027 | 1.5641 | 0.9829 | 0.0062 |
| item | 1.0000 | 0.9500 | 0.0042 | 0.7534 | 0.0026 | 1.5341 | 0.9860 | 0.0060 |
| user_item | 0.2500 | 0.9365 | 0.0047 | 0.7398 | 0.0031 | 1.5505 | 0.9779 | 0.0062 |
| user_item | 0.5000 | 0.9458 | 0.0041 | 0.7477 | 0.0027 | 1.8630 | 0.9827 | 0.0051 |
| user_item | 0.7500 | 0.9529 | 0.0037 | 0.7544 | 0.0025 | 2.0037 | 0.9868 | 0.0043 |
| user_item | 1.0000 | 0.9593 | 0.0036 | 0.7611 | 0.0025 | 1.9481 | 0.9899 | 0.0039 |

<details><summary>LaTeX (etapa3_ipw_cv.tex)</summary>

```latex
\begin{tabular}{lrrrrrrrr}
\toprule
propensity\_mode & gamma & val\_rmse\_mean & val\_rmse\_std & val\_mae\_mean & val\_mae\_std & fit\_time\_mean & val\_ips\_rmse\_mean & val\_ips\_rmse\_std \\
\midrule
item & 0.0000 & 0.9281 & 0.0048 & 0.7328 & 0.0031 & 1.7992 & 0.9774 & 0.0072 \\
item & 0.2500 & 0.9327 & 0.0050 & 0.7366 & 0.0031 & 1.7831 & 0.9756 & 0.0065 \\
item & 0.5000 & 0.9387 & 0.0049 & 0.7418 & 0.0030 & 1.8386 & 0.9786 & 0.0064 \\
item & 0.7500 & 0.9445 & 0.0045 & 0.7473 & 0.0027 & 1.5641 & 0.9829 & 0.0062 \\
item & 1.0000 & 0.9500 & 0.0042 & 0.7534 & 0.0026 & 1.5341 & 0.9860 & 0.0060 \\
user\_item & 0.2500 & 0.9365 & 0.0047 & 0.7398 & 0.0031 & 1.5505 & 0.9779 & 0.0062 \\
user\_item & 0.5000 & 0.9458 & 0.0041 & 0.7477 & 0.0027 & 1.8630 & 0.9827 & 0.0051 \\
user\_item & 0.7500 & 0.9529 & 0.0037 & 0.7544 & 0.0025 & 2.0037 & 0.9868 & 0.0043 \\
user\_item & 1.0000 & 0.9593 & 0.0036 & 0.7611 & 0.0025 & 1.9481 & 0.9899 & 0.0039 \\
\bottomrule
\end{tabular}
```
</details>

### Tabela: `etapa3_ipw_results` (Markdown)

| Modelo | Global RMSE (IC 95%) | IPS-RMSE (IC 95%) | MAE | Precision@10 | NDCG@10 | Coverage@10 | Pop. Média Top-10 | RMSE Baixa (<= 9 aval.) | RMSE Média (10-45 aval.) | RMSE Alta (> 45 aval.) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MF-Standard (gamma=0) | 0.9123 [0.9031, 0.9220] | 0.9507 [0.9342, 0.9676] | 0.7190 | 0.0617 | 0.0657 | 0.0583 | 136.9000 | 1.0133 [0.9445, 1.0763] | 0.9571 [0.9336, 0.9820] | 0.9001 [0.8893, 0.9112] |
| MF-IPW (item, gamma=0.25) | 0.9173 [0.9080, 0.9269] | 0.9480 [0.9317, 0.9652] | 0.7231 | 0.0381 | 0.0352 | 0.0672 | 93.7000 | 0.9949 [0.9257, 1.0591] | 0.9528 [0.9296, 0.9770] | 0.9077 [0.8967, 0.9187] |

<details><summary>LaTeX (etapa3_ipw_results.tex)</summary>

```latex
\begin{tabular}{lrrrrrrrrrr}
\toprule
Modelo & Global RMSE (IC 95\%) & IPS-RMSE (IC 95\%) & MAE & Precision@10 & NDCG@10 & Coverage@10 & Pop. Média Top-10 & RMSE Baixa (<= 9 aval.) & RMSE Média (10-45 aval.) & RMSE Alta (> 45 aval.) \\
\midrule
MF-Standard (gamma=0) & 0.9123 [0.9031, 0.9220] & 0.9507 [0.9342, 0.9676] & 0.7190 & 0.0617 & 0.0657 & 0.0583 & 136.9000 & 1.0133 [0.9445, 1.0763] & 0.9571 [0.9336, 0.9820] & 0.9001 [0.8893, 0.9112] \\
MF-IPW (item, gamma=0.25) & 0.9173 [0.9080, 0.9269] & 0.9480 [0.9317, 0.9652] & 0.7231 & 0.0381 & 0.0352 & 0.0672 & 93.7000 & 0.9949 [0.9257, 1.0591] & 0.9528 [0.9296, 0.9770] & 0.9077 [0.8967, 0.9187] \\
\bottomrule
\end{tabular}
```
</details>

---

## Seção 6 — Conclusões (~1 página)

### Figuras mapeadas
- `results/figures/etapas12_summary.png` (OK)
- `results/figures/etapa3_ipw_stratified.png` (OK)

---

## Visualizações Extras (`results/figures_extra/`, geradas via `uv run python -m src.visualizations`)

Todas exportadas em **PNG (300 DPI)** e **PDF vetorial** usando apenas Matplotlib e Seaborn, sem vazamento do conjunto de teste:

### 1. Treinamento (`results/figures_extra/training/`)
- `results/figures_extra/training/training_validation_curves.{png,pdf}` — Curvas de treino vs. validação (Fold 1) para MF, MF-IPW, VAE Linear e VAE Não Linear (evidencia o sobreajuste do VAE Não Linear após a época 181, gap final `+0.3069`).
- `results/figures_extra/training/vae_loss_decomposition.{png,pdf}` — Decomposição em Erro de Reconstrução, Divergência KL e ELBO (evidencia *posterior collapse* em $\beta=5.0$ com KL final `0.16 nats` vs. `18.68 nats` em $\beta=0.1$).
- `results/figures_extra/training/ppca_convergence.{png,pdf}` — Log-verossimilhança marginal exata no treino (monótona no EM), log-verossimilhança preditiva na validação e taxa $|\Delta \mathcal{L}_t|$ em escala log.

### 2. Otimização (`results/figures_extra/optimization/`)
- `results/figures_extra/optimization/cv_fold_boxplots.{png,pdf}` — Distribuição do Val RMSE nos 5 folds (com os 5 pontos individuais) para as melhores configurações dos 8 modelos (`results/tables/cv_fold_scores.csv`).
- `results/figures_extra/optimization/parallel_coordinates.{png,pdf}` — Coordenadas paralelas dos grids de hiperparâmetros da MF e do PPCA (evidenciando o cruzamento entre ótimo de Val RMSE e ótimo de Val NLL).

### 3. Avaliação e Exposição (`results/figures_extra/evaluation/`)
- `results/figures_extra/evaluation/ranking_at_k.{png,pdf}` — `Precision@K`, `NDCG@K`, `Hit-Rate@K` e `Coverage@K` para $K \in \{1, 5, 10, 20, 50\}$ (`results/tables/ranking_at_k.csv`).
- `results/figures_extra/evaluation/residual_distribution.{png,pdf}` — Densidade dos resíduos $e_{ui} = r_{ui} - \hat{r}_{ui}$ e viés condicional por nota real (`results/tables/residual_summary.csv`).
- `results/figures_extra/evaluation/lorenz_gini.{png,pdf}` — Curva de Lorenz (com zoom no Top-10%) e Índice de Gini da exposição Top-10 (`results/tables/lorenz_gini_summary.csv`).

---
