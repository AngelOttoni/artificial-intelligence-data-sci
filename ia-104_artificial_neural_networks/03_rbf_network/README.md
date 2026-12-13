# IA-104 · TP03 — Aproximação de funções com rede RBF

Especialização em Inteligência Artificial · UNIMONTES/PPGMCS · 2026

O [notebook](tp3_rbf_network.ipynb) apresenta a execução dos cinco treinamentos e os resultados. A implementação NumPy adapta o exemplo vetorizado 005.b do professor para três entradas, cinco gaussianas e saída linear.

## Reprodução

Use Python 3.12, instale as dependências de `requirements.txt` no ambiente virtual e prepare os [dados oficiais locais](data/README.md). Neste diretório, execute:

```sh
python -m src.experiment
python -m unittest discover -s tests -v
```

Também é possível executar o notebook. A opção `--output <diretório>` permite gerar uma cópia dos resultados fora de `results/`.

## Protocolo

- Os cinco treinamentos usam k-means de Lloyd com inicialização k-means++, sementes 42 a 46 e distância euclidiana. O critério de parada é a repetição das atribuições, com limite de 100 iterações. Um grupo vazio recebe a amostra com maior distância ao centro atribuído entre os grupos que podem ceder uma observação. A única aleatoriedade é a escolha inicial dos centros.
- A largura global σ é a média das dez distâncias euclidianas entre pares distintos de centros. Os cinco pesos da saída linear sem viés são obtidos por mínimos quadrados via SVD. O EQM é a média dos resíduos quadráticos nas 20 amostras de treino.
- A Tabela 1 mantém o traço em épocas. O CSV registra as iterações do k-means em campo separado, incluindo a passagem que confirma a estabilização. O tempo de cada ajuste é medido uma vez com `perf_counter`, incluindo inicialização, k-means, largura e pesos, sem leitura de dados, cálculo das métricas ou gráficos. As medições em segundos dependem do ambiente e incluem custos de primeira execução.
- O teste usa as cinco amostras do enunciado e os pesos já ajustados. O erro percentual absoluto é 100 × |d − ŷ| / d. A seleção do modelo usa MAPE e, em caso de empate, variância populacional dos erros absolutos percentuais. Persistindo o empate, usa-se a ordem dos identificadores.

## Resultados para o relatório

| Artefato | Conteúdo |
| --- | --- |
| [Resumo do treino](results/training_summary.csv) e [centros](results/centers.csv) | EQM, tempo, iterações do k-means, inércia, centros, largura, pesos e tamanho dos grupos |
| [Atribuições](results/training_assignments.csv), [modelos](results/models/) e [metadados](results/experiment_metadata.json) | Grupo e predição por amostra, parâmetros iniciais e finais e protocolo |
| `results/test_predictions.csv`, [erros individuais](results/test_errors.csv) e [métricas](results/test_metrics.csv) | Tabela 2 completa, erros por amostra, MAPE e variância. A tabela com os atributos e alvos oficiais é local, como nos TPs anteriores. |
| [Figura em PDF](results/figures/rbf_slice.pdf), [PNG a 300 dpi](results/figures/rbf_slice.png) e [valores do corte](results/slice.csv) | Aproximação e referência estimada ao lado das cinco contribuições gaussianas ponderadas |

### Interpretação do treino e do teste

T4 teve o menor EQM de treino (0,000365504) e foi escolhido para a figura. Seus cinco centros são médias de grupos com 3, 5, 5, 4 e 3 amostras, com largura global σ = 0,676706. Eles cobrem regiões distintas dos dados, incluindo dois grupos com x₁ alto e x₃ baixo, separados sobretudo pelas coordenadas x₁ e x₂. O [CSV dos centros](results/centers.csv) preserva as coordenadas. T4 teve a maior inércia do k-means entre as execuções (1,326752). O k-means otimiza a representação dos atributos de entrada. O EQM também depende do alvo e do ajuste da saída, o que explica o ordenamento diferente.

T1 e T3 chegaram à mesma solução em seis e três iterações, respectivamente, e empataram no menor MAPE (6,2750%) e na mesma variância (29,1830 p.p.²). T1 é a escolha operacional pelo identificador. T2 teve a menor variância (22,8285 p.p.²), com MAPE de 7,9173%. A recomendação vale para as cinco amostras observadas.

### Corte unidimensional e referência

A figura varia x₁ dentro da faixa observada, com x₂ e x₃ fixados nas medianas de treino. Como a função geradora não foi fornecida e os dados não contêm observações nesse corte, a curva tracejada é **uma referência estimada**. Ela foi calculada por ponderação pelo inverso do quadrado da distância em 3D (IDW), usando apenas as 20 amostras de treino. A proximidade a essa curva descreve a relação entre duas aproximações feitas sobre os mesmos dados. As cinco contribuições do painel direito somam a saída do T4.

### Comparação com o TP001

A [MLP do TP001](../01_mlp_backpropagation/) ajusta camadas sigmoides por retropropagação iterativa. A RBF separa a escolha geométrica dos centros do ajuste linear da saída em uma única resolução, o que reduz o trabalho iterativo na fase supervisionada. A RBF é indicada para aproximação local quando os centros cobrem a região de interesse. A MLP é adequada quando se deseja aprender representações flexíveis por ajuste conjunto das camadas. As 20 amostras usadas para treinar a RBF foram o teste do TP001. Como os trabalhos usam conjuntos de teste e protocolos diferentes, tempos e erros de cada um descrevem seus próprios experimentos.
