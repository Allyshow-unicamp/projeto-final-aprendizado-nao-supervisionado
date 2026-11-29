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
