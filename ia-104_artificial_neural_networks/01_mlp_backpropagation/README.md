# IA-104 · TP01 — Aproximação de função com MLP

Especialização em Inteligência Artificial · UNIMONTES/PPGMCS · 2026

O [notebook](tp1_mlp_backpropagation.ipynb) reúne a derivação, uma atualização demonstrativa, os cinco treinamentos e a análise dos itens 1 a 6 do TP001. A rede 3–10–1 estima a energia normalizada por meio de ativações logísticas nas duas camadas.

## Reprodução

1. Use Python 3.12 e um ambiente virtual. Neste diretório, instale as versões verificadas com `python -m pip install -r requirements.txt` se necessário.
2. Prepare os [dados oficiais locais](data/README.md).
3. Abra o notebook em um cliente Jupyter com o kernel do ambiente. Reinicie o kernel e execute todas as células em ordem. A execução regenera os arquivos em `results/`.
4. Execute `python -m unittest discover -s tests -v` neste diretório. Os testes de integração leem as tabelas geradas e repetem os cinco treinamentos.

Antes de versionar o notebook após nova execução, limpe a saída da célula marcada `local-data`, que exibe os dados de teste. Os TXT e o CSV com as entradas são ignorados pelo Git.

## Decisões e resultados

- [Núcleo NumPy](src/mlp.py) com atualização por amostra, ordem fixa e gradientes calculados antes de alterar os pesos. As sementes 42 a 46 controlam somente a inicialização uniforme de pesos e vieses.
- [Protocolo](src/experiment.py) com taxa 0,01 e parada no primeiro custo inferior a 0,01 após uma época completa. O custo segue os exemplos 003.a e 003.b e corresponde à metade do MSE convencional. O limite de 10 mil épocas é uma proteção.
- [Métricas](src/metrics.py) com MAPE e variância populacional dos erros percentuais absolutos. A média com sinal e a variância amostral são complementares.
- [Tabela 1](results/training_summary.csv), [históricos](results/training_history.csv) e [curvas](results/figures/learning_curves.pdf) de T1 e T3. O histórico começa na época 1. O resumo registra também o custo anterior à primeira atualização.
- A Tabela 2 local fica em `results/test_predictions.csv`. As últimas duas linhas contêm as médias e variâncias. Os [erros individuais](results/relative_errors.csv) e as [métricas](results/test_metrics.csv) permitem conferir a comparação. T3 obteve o menor MAPE (19,15%) entre as cinco redes. A seleção no próprio teste limita a extrapolação para novas amostras.
- [Metadados](results/experiment_metadata.json) registram ambiente e parâmetros. Os arquivos em `results/models/` preservam os pesos e vieses finais de cada execução.
