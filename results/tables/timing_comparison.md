| Modelo | Backend | Treino (s) | Inferência Teste 20K (ms) | Inferência Matriz 1.58M (ms) |
| --- | --- | --- | --- | --- |
| MF (SGD Ref.) | Python CPU (20 ep) | 11.7369 | 0.9160 | 15.1340 |
| MF (SGD PyTorch) | PyTorch cuda (30 ep) | 2.2529 | 0.9750 | 5.1010 |
| PPCA (EM) | NumPy BLAS CPU (80 ep) | 1.9713 | 1.3250 | 3.0620 |
| VAE Linear (CPU) | PyTorch CPU (500 ep) | 2.5498 | 12.4570 | 2.2490 |
| VAE Não Linear (CPU) | PyTorch CPU (500 ep) | 3.2728 | 1.5150 | 1.4530 |
| VAE Linear (CUDA) | PyTorch CUDA (500 ep) | 1.2825 | 0.3990 | 1.9430 |
| VAE Não Linear (CUDA) | PyTorch CUDA (500 ep) | 0.9882 | 0.5480 | 1.9970 |
