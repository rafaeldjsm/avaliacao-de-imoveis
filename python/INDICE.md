# Avaliação de imóveis — módulos Python

Módulos documentados e testados que acompanham a ferramenta RegLin.
Vieram do repositório Engenharia (`melhorados/avaliacao/`) na
reorganização por tema de 22/12/2026.

| Arquivo | Origem | O que entrega |
|---|---|---|
| `ross_heidecke.py` | `historico/Depreciacao_ross_heidecke.ipynb`, `historico/idade_ref.csv` | `kr`/`kh`/`krh`, método evolutivo completo, tabela de idade referencial e tabela `krh` vetorizada |
| `teste_ross_heidecke.py` | — | Confere contra os outputs salvos do notebook original: `python3 teste_ross_heidecke.py` |

A regressão linear consolidada é a ferramenta web da raiz
(`index.html` + `reglin_core.py`); aqui fica o que é cálculo de
avaliação fora do navegador, começando pela depreciação Ross-Heidecke.
