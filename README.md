# Projeto Final — Aprendizado Não Supervisionado (MC847 / UNICAMP)

**Tema:** Modelos de Recomendação e Análise de Espaços Latentes no conjunto de dados **MovieLens 100K**.

Este repositório contém a implementação completa, reprodutível e executada das Etapas 1, 2 e 3 do Trabalho Final de MC847 (2s2026), utilizando gerenciamento de dependências com [`uv`](https://docs.astral.sh/uv/) e semente aleatória fixa (`SEED = 42`).

## Estrutura do Repositório

```text
.
├── data/                                # MovieLens 100K (baixado automaticamente)
├── src/                                 # Módulos auxiliares importados pelo notebook
│   ├── metrics.py                       # RMSE, MAE, NLL, Precision@10, Hit-Rate@10, NDCG@10, Bootstrap
│   ├── models.py                        # Wrappers/implementações (CV, MF-SGD, PPCA, VAE, MF-IPW)
│   ├── latent_analysis.py               # PCA 2D, t-SNE, Ridge, LogisticRegression, Jaccard/Distâncias
│   └── visualizations.py                # 8 visualizações estáticas extras (treinamento, otimização, avaliação)
├── results/                             # Saídas geradas automaticamente para o relatório
│   ├── figures/                         # Gráficos principais em alta resolução (.png e .pdf)
│   ├── figures_extra/                   # 8 visualizações extras (training/, optimization/, evaluation/)
│   ├── tables/                          # Tabelas consolidadas (.csv, .md e .tex)
│   └── SUMMARY_FOR_REPORT.md            # Resumo consolidado de tabelas e figuras por seção
├── unsupervised_assignment_2s2026.ipynb # Notebook principal preenchido e executado
├── pyproject.toml                       # Dependências do projeto
├── uv.lock                              # Lockfile gerado pelo uv
├── .python-version                      # Versão do Python (3.12)
└── README.md                            # Instruções de reprodução
```

## Como Reproduzir

Certifique-se de ter o `uv` instalado (`curl -LsSf https://astral.sh/uv/install.sh | sh`).

```bash
# 1. Criar o ambiente
uv sync

# 2. Abrir o Jupyter Lab
uv run --with jupyter jupyter lab
```

Para executar todo o notebook em modo *headless* do zero e regenerar todas as tabelas e figuras em `results/`:

```bash
uv run --with jupyter jupyter nbconvert --to notebook --execute --inplace unsupervised_assignment_2s2026.ipynb
```

Para gerar as 8 visualizações estáticas extras em `results/figures_extra/` (PNG 300 DPI + PDF vetorial):

```bash
uv run python -m src.visualizations
```

## Protocolo Experimental

- **Reprodutibilidade:** `set_seed(42)` fixado antes da divisão de dados e da inicialização de cada modelo.
- **Divisão de Dados:** 80% treino / 20% teste estratificado por usuário (`split_ratings`), garantindo ao menos uma avaliação por filme no treino.
- **Prevenção de Vazamento:** seleção de hiperparâmetros via validação cruzada estratificada por usuário ($K=5$ folds) exclusivamente dentro do conjunto de treino (80%); o conjunto de teste (20%) é avaliado uma única vez após o re-treino completo.
- **Métricas:** RMSE e MAE (previsões limitadas a $[1, 5]$), NLL (para modelos probabilísticos), métricas de ranking Top-10 (`Precision@10`, `Hit-Rate@10`, `NDCG@10` com itens candidatos fora do treino do usuário e relevância $r_{ui} \ge 4$) e intervalos de confiança de 95% via *bootstrap* (1.000 reamostragens).

---

## Principais Resultados Obtidos

### 1. Análise Exploratória e Evidências de Ausência Não Aleatória (MNAR)
A matriz do MovieLens 100K possui **93,70% de esparsidade**, forte cauda longa no número de avaliações por filme (1 a 583; mediana 27) e correlação positiva expressiva entre popularidade e nota média ($r = 0{,}52$).

![Análise Exploratória — Distribuição de Notas e Evidências de MNAR](results/figures/eda_ratings_sparsity.png)

---

### 2. Etapas 1 e 2 — Desempenho Preditivo, Ranking Top-10 e Tempo de Execução

| Modelo | Config. (5-fold CV) | Test RMSE (IC 95%) | Test MAE | Test NLL | Precision@10 | Hit-Rate@10 | NDCG@10 | Coverage@10 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Aditiva** | $\lambda_u=5, \lambda_i=3$ | `0.9355 [0.9259, 0.9450]` | `0.7387` | — | `0.0609` | `0.3466` | `0.0618` | `1.8%` |
| **PCA c/ Imputação** | $k=10$ | `0.9735 [0.9633, 0.9832]` | `0.7697` | — | `0.0025` | `0.0205` | `0.0044` | `1.7%` |
| **MF (com vieses)** | $k=40, \lambda_z=0.1, \lambda_b=0.05$ | **`0.9123 [0.9031, 0.9220]`** | **`0.7190`** | — | `0.0617` | `0.3671` | `0.0657` | `5.8%` |
| **MF (sem vieses)** | $k=40, \lambda_z=0.1$ | `0.9283 [0.9190, 0.9384]` | `0.7354` | — | **`0.0833`** | **`0.4295`** | **`0.0978`** | **`38.4%`** |
| **PPCA (EM)** | $k=20, \sigma^2=2.0$ | `0.9195 [0.9096, 0.9297]` | `0.7193` | `1.4941` | `0.0014` | `0.0140` | `0.0014` | `11.4%` |
| **PPCA (ótimo NLL)** | $k=2, \sigma^2=1.0$ | `0.9295 [0.9195, 0.9397]` | `0.7252` | **`1.3603`** | `0.0003` | `0.0032` | `0.0002` | `3.7%` |
| **VAE Linear** | $k=20, \sigma^2=2.0, \beta=1.0$ | `0.9317 [0.9219, 0.9414]` | `0.7310` | `1.5002` | `0.0018` | `0.0161` | `0.0016` | `10.9%` |
| **VAE Não Linear** | $k=20, \sigma^2=2.0, h=64$ | `0.9592 [0.9492, 0.9698]` | `0.7485` | `1.5064` | `0.0015` | `0.0140` | `0.0013` | `14.9%` |

![Resumo Comparativo das Etapas 1 e 2 — RMSE, NDCG@10 e Tempo de Treino](results/figures/etapas12_summary.png)

#### Fatoração de Matrizes: Com vs. Sem Vieses (Validação Cruzada)
Os vieses aditivos reduzem o RMSE em `-0,0160`, mas o modelo sem vieses gera listas Top-10 significativamente superiores em `NDCG@10` (`0,0978` vs. `0,0657`) e cobertura (`38,4%` vs. `5,8%`).

![MF com e sem vieses na validação cruzada](results/figures/etapa1_mf_cv.png)

#### PPCA (EM): Dissociação entre Ótimo de RMSE e Ótimo de NLL
O ótimo em RMSE ocorre em $(k=20, \sigma^2=2{,}0)$ pela regularização mais forte do prior, enquanto o ótimo em NLL ocorre em $(k=2, \sigma^2=1{,}0)$, calibrado à variância real do ruído.

![PPCA — Mapas de calor de Val RMSE, Val NLL e convergência do EM](results/figures/etapa2_ppca_cv.png)

#### VAE Transdutivo: Convergência do ELBO e Sobreajuste do Decodificador Não Linear
O VAE Não Linear (`h=64`, `Tanh`) continua elevando o ELBO de treino acima do VAE Linear, mas piora o RMSE no teste (`0,9592` vs. `0,9317`), evidenciando sobreajuste nos dados esparsos.

![Convergência do ELBO no VAE Linear, Não Linear e variação de beta](results/figures/vae_convergence.png)

---

### 3. Tarefa 2.3 — Análise Comparativa dos Espaços Latentes ($k = 10$)

Na sondagem linear sem vazamento (5-fold CV sobre $\mathbb{R}^{10}$), **PPCA** e **VAE Linear** apresentam a melhor recuperação de atributos demográficos dos usuários (gênero e idade) e ano dos filmes, enquanto o **PCA Imputado** concentra fortemente popularidade ($R^2 = 0{,}6135$) e a **MF (com vieses)** isola a popularidade no viés $b_i$ ($R^2 = 0{,}0081$).

![Sondagem Linear dos Espaços Latentes — Ridge R2 e LogisticRegression ROC-AUC](results/figures/latent_probing.png)

**Alinhamento Estrutural entre Espaços (invariante a rotação e escala):** PPCA e VAE Linear compartilham de longe a geometria mais alinhada (`Spearman = 0,570` em filmes e `0,813` em usuários; `Jaccard@10 = 0,087` e `0,160`).

![Similaridade Estrutural entre Espaços — Spearman e Jaccard Top-10](results/figures/space_similarity.png)

![Projeção t-SNE 2D dos Embeddings de Filmes nos Quatro Modelos](results/figures/latent_items_tsne.png)

---

### 4. Etapa 3 — Projeto Investigativo (Sugestão A: MNAR / MF-IPW)

Ponderar a perda da MF pelo inverso da propensão de observação ($w_i \propto \hat{p}_i^{-\gamma}$, com $\gamma = 0{,}25$ selecionado via 5-fold CV por IPS-RMSE) reduziu significativamente o erro nos filmes de **baixa popularidade** ($\Delta = -0{,}0184\;[-0{,}0297, -0{,}0067]$) e **média popularidade** ($\Delta = -0{,}0042\;[-0{,}0074, -0{,}0012]$) e ampliou a norma $\|\mathbf{w}_i\|_2$ dos itens de nicho, evidenciando o trade-off frente aos filmes populares ($\Delta = +0{,}0076$).

![Etapa 3 — Erro Estratificado por Popularidade, IPS-RMSE e Norma dos Embeddings](results/figures/etapa3_ipw_stratified.png)

---

### 5. Visualizações Extras — Treinamento, Otimização e Exposição (`results/figures_extra/`)

#### Treinamento e Convergência
- **Treino vs. Validação (Fold 1):** evidencia o sobreajuste do VAE Não Linear após a época 181 (`gap = +0,3069`) em contraste com o platô estável do VAE Linear.

![Curvas de Treinamento vs. Validação](results/figures_extra/training/training_validation_curves.png)

- **Decomposição da Perda do VAE:** separa reconstrução, divergência KL e ELBO, evidenciando *posterior collapse* em $\beta = 5{,}0$ (`KL = 0,16 nats`) frente ao sobreajuste em $\beta = 0{,}1$ (`KL = 18,68 nats`).

![Decomposição da Função Objetivo do VAE](results/figures_extra/training/vae_loss_decomposition.png)

- **Convergência do PPCA (EM):** crescimento monótono da log-verossimilhança marginal exata no treino, estabilidade na validação e queda rápida de $|\Delta \mathcal{L}_t|$ abaixo de $10^{-4}$ por volta da iteração 15.

![Convergência e Estabilidade do EM no PPCA](results/figures_extra/training/ppca_convergence.png)

#### Otimização e Estabilidade
- **Estabilidade entre Folds (5-fold CV):** distribuição completa do RMSE de validação com os 5 folds individuais sobrepostos para as melhores configurações de cada modelo.

![Boxplot dos 5 Folds de Validação Cruzada](results/figures_extra/optimization/cv_fold_boxplots.png)

- **Coordenadas Paralelas:** exploração conjunta dos hiperparâmetros da MF e do PPCA, expondo visualmente o cruzamento entre ótimo de RMSE e ótimo de NLL.

![Coordenadas Paralelas — MF e PPCA Grid CV](results/figures_extra/optimization/parallel_coordinates.png)

#### Avaliação de Ranking, Resíduos e Concentração
- **Ranking em Função de $K \in \{1, 5, 10, 20, 50\}$:** confirma a liderança consistente da `MF (sem vieses)` em `Precision@K`, `NDCG@K`, `Hit-Rate@K` e `Coverage@K` (~79% de cobertura em $K=50$).

![Métricas de Ranking e Cobertura por K](results/figures_extra/evaluation/ranking_at_k.png)

- **Diagnóstico de Resíduos ($e_{ui} = r_{ui} - \hat{r}_{ui}$):** assimetria negativa (`skew = -0,35 a -0,42`) e regressão à média em todos os modelos (superestimação de notas 1–2 e subestimação de nota 5).

![Distribuição dos Resíduos e Viés Condicional por Nota](results/figures_extra/evaluation/residual_distribution.png)

- **Curva de Lorenz e Índice de Gini (Top-10):** `MF (sem vieses)` reduz o Gini para `0,929` e corta a concentração no Top-1% de filmes quase pela metade (`45,6%`), enquanto `MF-IPW` (`0,989`) desloca recomendações para filmes menos populares mas mantém alta concentração em poucos itens de nicho.

![Curva de Lorenz e Índice de Gini — Exposição Top-10](results/figures_extra/evaluation/lorenz_gini.png)

> O mapeamento completo de todas as **26 figuras** (18 principais + 8 extras) e **20 tabelas** (em CSV, Markdown e LaTeX) para cada seção do relatório final está disponível em [`results/SUMMARY_FOR_REPORT.md`](results/SUMMARY_FOR_REPORT.md).
