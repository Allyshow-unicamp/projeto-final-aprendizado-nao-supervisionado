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
│   └── latent_analysis.py               # PCA 2D, t-SNE, Ridge, LogisticRegression, Jaccard/Distâncias
├── results/                             # Saídas geradas automaticamente para o relatório
│   ├── figures/                         # Gráficos em alta resolução (.png e .pdf)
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

## Protocolo Experimental

- **Reprodutibilidade:** `set_seed(42)` fixado antes da divisão de dados e da inicialização de cada modelo.
- **Divisão de Dados:** 80% treino / 20% teste estratificado por usuário (`split_ratings`), garantindo ao menos uma avaliação por filme no treino.
- **Prevenção de Vazamento:** seleção de hiperparâmetros via validação cruzada estratificada por usuário ($K=5$ folds) exclusivamente dentro do conjunto de treino (80%); o conjunto de teste (20%) é avaliado uma única vez após o re-treino completo.
- **Métricas:** RMSE e MAE (previsões limitadas a $[1, 5]$), NLL (para modelos probabilísticos), métricas de ranking Top-10 (`Precision@10`, `Hit-Rate@10`, `NDCG@10` com itens candidatos fora do treino do usuário e relevância $r_{ui} \ge 4$) e intervalos de confiança de 95% via *bootstrap* (1.000 reamostragens).
