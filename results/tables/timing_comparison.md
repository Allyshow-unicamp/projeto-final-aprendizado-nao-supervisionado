| Modelo | Backend | Treino (s) | Inferência Teste 20K (ms) | Inferência Matriz 1.58M (ms) |
| --- | --- | --- | --- | --- |
| MF (SGD Ref.) | Python CPU (20 ep) | 11.1967 | 0.9970 | 7.1080 |
| MF (SGD PyTorch) | PyTorch cuda (30 ep) | 2.1798 | 0.9660 | 3.7160 |
| PPCA (EM) | NumPy BLAS CPU (80 ep) | 1.6312 | 1.1500 | 3.1200 |
| VAE Linear (CPU) | PyTorch CPU (500 ep) | 2.5845 | 0.4820 | 1.4920 |
| VAE Não Linear (CPU) | PyTorch CPU (500 ep) | 3.0689 | 1.3700 | 1.6360 |
| VAE Linear (CUDA) | PyTorch CUDA (500 ep) | 1.2640 | 0.4240 | 1.8500 |
| VAE Não Linear (CUDA) | PyTorch CUDA (500 ep) | 0.9439 | 0.5240 | 1.9750 |
