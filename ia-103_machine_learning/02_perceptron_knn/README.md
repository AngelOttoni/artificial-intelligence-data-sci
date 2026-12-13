# TP2 — Perceptron e KNN | IA-103

Implementação e comparação de Perceptron e KNN em dados sintéticos e na base Iris.

## Entrega

O notebook executado reúne o código, os resultados e a análise final dos dois
problemas. Os dados originais vieram da UCI. O notebook contém as 24 verificações de funcionamento e as 80 avaliações da validação cruzada
(oito cenários × cinco partições × dois classificadores), com saídas salvas.
A exploração da Iris inclui estatísticas dos quatro atributos, seis gráficos de
pares e a preparação do problema binário com as medidas da pétala. A busca de
parâmetros e a avaliação dos classificadores na Iris foram realizadas em dez
divisões estratificadas de treinamento, validação e teste.

## Organização

- `ML_IA_Trabalho_Pratico_2.pdf`: enunciado local, preservado e ignorado pelo Git.
- `data/`: dados originais e documentação da procedência e integridade.
- `requirements.txt`: versões das dependências verificadas.
- `tp2_perceptron_knn.ipynb`: notebook executado com implementações, verificações, experimentos sintéticos, exploração da Iris, gráficos e análise final.
- `results/`: resultados por partição, resumos e figuras selecionadas. O notebook incorpora todos os gráficos.

## Ambiente e execução

Ambiente existente na raiz do repositório: `.my_venv`, com Python 3.12.3.
A partir da raiz do repositório, ativar com:

```bash
source .my_venv/bin/activate
```

Para reproduzir as dependências em um ambiente Python 3.12:

```bash
python -m pip install -r ia-103_machine_learning/02_perceptron_knn/requirements.txt
python -m pip check
```

Selecionar esse mesmo interpretador no editor de notebooks. `ipykernel` permite
executar células; `nbformat` e `nbclient` permitem validar e executar o notebook
programaticamente. Não é necessário instalar um kernel global.

Os arquivos da Iris estão disponíveis localmente; a execução futura do notebook
não dependerá de novo download. O notebook deverá ser executado a partir desta
pasta, com leitura de `data/iris.data`. As versões fixadas cobrem as dependências
diretas; o arquivo não é um lock completo de dependências transitivas.

## Resultados gerados localmente

A execução completa regenera `results/synthetic_data.csv` pelas sementes
registradas e `results/iris_binary.csv` a partir de `data/iris.data`. Também
exporta as 15 páginas `results/iris_knn_surfaces_k*.png`, já incorporadas ao
notebook. Esses 17 arquivos são ignorados pelo Git. As tabelas de avaliação,
as atribuições das partições e as demais figuras são versionadas.

## Experimentos sintéticos

Os cenários combinam 100 ou 400 amostras, classes 50/50 ou 80/20 e médias
(0, 1) ou (0, 5), com variância unitária nos dois atributos. Os parâmetros são
fixados antes da avaliação: Perceptron com η=0,01 e até 1.000 épocas; KNN com
K=5 e distância Euclidiana. A validação cruzada estratificada utiliza cinco
partições idênticas para os dois algoritmos. Sementes e parâmetros estão
registrados em `results/synthetic_cv.csv`.

- `synthetic_data.csv` (gerado localmente): 2.000 amostras geradas, identificadas por cenário.
- `synthetic_cv.csv`: 80 avaliações, com acurácia, acurácia balanceada, referência
  majoritária, tempos de ajuste e predição e convergência do Perceptron.
- `synthetic_summary.csv`: médias e desvios-padrão entre as partições.
- `synthetic_convergence.csv`: convergência e épocas por cenário.
- `synthetic_comparison.png`: comparação de acurácia e tempos.
- `synthetic_surfaces_n100.png` e `synthetic_surfaces_n400.png`: superfícies dos
  modelos ajustados no treinamento da primeira partição, com teste identificado.

A execução do notebook recria os arquivos dos experimentos em `results/`.
As sementes reproduzem dados e divisões; os tempos dependem do ambiente e da
carga da máquina. Não são realizadas buscas de parâmetros nos conjuntos de teste.

## Exploração da Iris

A leitura preserva os 150 registros de `data/iris.data`, com verificação do
SHA-256. São geradas estatísticas gerais e por espécie, os seis gráficos de pares
e a visualização do problema binário definido no enunciado.

- `results/iris_class_counts.csv`: contagem por espécie.
- `results/iris_descriptive.csv`: estatísticas dos quatro atributos.
- `results/iris_descriptive_by_species.csv`: estatísticas por atributo e espécie.
- `results/iris_feature_pairs.png`: seis combinações de atributos.
- `results/iris_binary.csv` (gerado localmente): identificação das amostras, atributos da pétala,
  espécie original e rótulo binário (+1 para Setosa; −1 para as demais).
- `results/iris_binary_scatter.png`: distribuição das duas classes.

As tabelas e os gráficos também estão incorporados ao notebook. Os dados
originais permanecem sem alterações; a preparação binária é salva separadamente.

## Busca de parâmetros na Iris

O código desta etapa utiliza identificadores e comentários em inglês. As dez
repetições utilizam sementes de 100 a 109, com 90 amostras de treinamento, 30 de
validação e 30 de teste. Os índices são compartilhados entre os classificadores.
A seleção não utiliza a acurácia de teste e não há reajuste após a seleção.

O Perceptron avalia cinco taxas (0,001; 0,01; 0,1; 0,3; 1,0). O KNN avalia K de
1 a 90 nas três métricas. Os critérios de seleção e desempate estão documentados
no notebook. As tabelas e figuras ficam em `results/`:

- `iris_perceptron_search.csv`: 50 candidatos, com convergência, épocas e acurácia.
- `iris_knn_search.csv`: 2.700 candidatos, com acurácia de treino e validação.
- `iris_selected_parameters.csv`: parâmetros escolhidos em cada repetição.
- `iris_test_results.csv` e `iris_test_summary.csv`: avaliação final e resumo.
- `iris_test_predictions.csv`: rótulos e predições individuais dos testes.
- `iris_split_assignments.csv`: conjunto de cada amostra em cada repetição.
- `iris_feature_overlap.csv`: medidas da pétala repetidas entre conjuntos.
- `iris_perceptron_summary.csv` e `iris_knn_summary.csv`: resumos da busca.
- `iris_parameter_search.png`: curvas da busca de parâmetros.
- `iris_perceptron_surfaces.png`: superfícies das cinco taxas na repetição 1.
- `iris_knn_surfaces_k*.png` (exportação local): 15 páginas, cobrindo as 270 combinações de K e métrica
  na repetição 1. Todas as páginas também estão incorporadas ao notebook.

A repetição 1 foi definida previamente para ilustrar as superfícies, sem escolha
pela acurácia. São preservados os dados originais, inclusive medidas iguais em
linhas distintas. Os resultados repetidos não são testes independentes.

## Análise final

A discussão dos dois problemas está consolidada na última seção do notebook,
com resultados, convergência, parâmetros, custo computacional e limitações.
As três discussões parciais foram substituídas por uma análise única e concisa,
planejada para o limite de duas páginas de texto. A paginação depende do formato
de exportação; o notebook não possui páginas fixas. Código e saídas dos
experimentos foram preservados nesta etapa.
