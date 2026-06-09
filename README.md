# Global Solution — NASA POWER

Estimativa de irradiância solar e potencial fotovoltaico em capitais brasileiras usando dados da NASA POWER e modelos de machine learning.

## Integrantes

| Nome | RM |
| --- | --- |
| Edson Leonardo | RM 553737 |
| Gustavo Bezerra Assumção | RM 553076 |
| Jó Sales | RM 552679 |
| Miguel Garcez de Carvalho | RM 553768 |
| Vinicius Souza e Silva | RM 552781 |

## Problema analisado

Quais fatores meteorológicos ajudam a estimar a irradiância solar diária e o potencial de geração fotovoltaica em capitais brasileiras com perfis climáticos distintos?

## Como rodar

Via Jupyter (recomendado):

```powershell
jupyter notebook notebooks/gs_nasa_power.ipynb
```

Ou direto pelo terminal:

```powershell
python src/gs_nasa_power.py
```

Na primeira execução, o projeto baixa dados diários da NASA POWER para São Paulo, Brasília, Fortaleza e Porto Alegre (2019–2024) e salva em `data/raw/` para evitar downloads repetidos.

## Saídas geradas

| Arquivo | O que é |
| --- | --- |
| `notebooks/gs_nasa_power.ipynb` | Notebook com toda a análise |
| `data/processed/nasa_power_capitais.csv` | Base consolidada e com features derivadas |
| `outputs/relatorio_gs_nasa_power.pdf` | Relatório final |
| `outputs/figures/` | Gráficos do relatório |
| `outputs/metricas_modelos.csv` | Comparativo entre modelos testados |
| `outputs/predicoes_2024.csv` | Previsões do conjunto de teste temporal |
| `outputs/importancia_variaveis.csv` | Importância das variáveis do modelo principal |

## Melhor resultado

**Random Forest (scikit-learn)** — MAE `0.5881` · RMSE `0.8294` · R² `0.7778`