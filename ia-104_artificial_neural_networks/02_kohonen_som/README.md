# IA-104 · TP02 — Rede Auto-Organizável de Kohonen

Especialização em Inteligência Artificial · UNIMONTES/PPGMCS · 2026

O [notebook](tp2_kohonen_som.ipynb) executa o experimento e apresenta os resultados. O núcleo é uma adaptação NumPy do exemplo vetorizado 004.b disponibilizado pelo professor da disciplina para quatro atributos e uma grade 3 × 3.

## Reprodução

Use Python 3.12, instale as dependências de `requirements.txt` no ambiente virtual e prepare os [dados oficiais locais](data/README.md). Neste diretório, execute:

```sh
python -m src.experiment
python -m unittest discover -s tests -v
```

A primeira execução regenera os resultados em `results/`. Também é possível executar o notebook com o kernel do mesmo ambiente. Os testes comparam os cinco treinamentos contra uma referência escalar e recalculam métricas a partir dos pesos finais. Use `--output <diretório>` para gerar uma cópia dos resultados pela linha de comando.

## Protocolo

- Cinco sementes de 42 a 46, gerador PCG64 e pesos uniformes em [0, 1), usando a mesma ordem do TXT em todas as épocas. A aprendizagem é por amostra, com distância euclidiana e vizinhança gaussiana. O decaimento usa índice de época a partir de zero. São 500 épocas com η₀ = 0,5, σ₀ = 1,5 e τ = 100 para ambos.
- O erro médio de quantização (EMQ) é a média das distâncias euclidianas aos vencedores, medida com os pesos ao fim de cada época. A estabilização é registrada ao completar a primeira sequência de dez diferenças absolutas estritamente inferiores a 0,0001 entre EMQs consecutivos, mantendo as 500 épocas.
- Os neurônios seguem as colunas da Figura 1, de cima para baixo, a partir da esquerda. Empates de distância favorecem o menor identificador. As vitórias durante treino são contadas antes de cada atualização. A ocupação é medida com os pesos finais.
- O erro topográfico é a fração de amostras cujos dois protótipos mais próximos ficam em células sem aresta comum. A U-Matrix exibe as distâncias nas arestas e a média das arestas incidentes nas células dos neurônios. O teste usa os pesos congelados e variância populacional.

## Resultados para o relatório

| Artefato | Conteúdo |
| --- | --- |
| [Resumo](results/training_summary.csv) e [histórico](results/training_history.csv) | Resultados finais e EMQ das 500 épocas por modelo |
| [Atribuições](results/training_assignments.csv) e [ativações](results/neuron_activations.csv) | Vencedores por amostra, ocupação final e contagem de vitórias por neurônio |
| [Modelos](results/models/) e [metadados](results/experiment_metadata.json) | Pesos iniciais e finais, parâmetros, ambiente e hashes dos dados |
| [Distâncias](results/neighbor_distances.csv) | Distâncias entre protótipos vizinhos |
| [Mapa e curva](results/figures/learning_curves.pdf) e [U-Matrix](results/figures/u_matrix.pdf) | PDF vetorial e PNG a 300 dpi |
| `results/test_predictions.csv`, [erros individuais](results/test_errors.csv) e [métricas](results/test_metrics.csv) | Tabela 2 com T5, erros por amostra, média, variância e erro topográfico. A tabela com os atributos é local, seguindo o TP001. |

### Interpretação

As sementes alteraram o início das curvas e a contagem de vitórias. Todos estabilizaram na época 160 e encerraram com EMQ de treino igual a 0,180870 e sete neurônios ocupados. Em T1, N2 e N5 ficaram vazios ao final, embora tenham vencido 10 e 1 vezes, respectivamente. T2, T3 e T4 tiveram um neurônio sem vitórias cada. As matrizes finais são idênticas após alinhar as simetrias da grade, o que explica os vencedores com identificadores diferentes para algumas amostras.

Na U-Matrix de T1, as 12 distâncias entre vizinhos têm o maior salto entre 0,342 e 0,495. Um corte exploratório em 0,42 conecta células por arestas curtas, permitindo que protótipos vazios façam a ligação. Resultam quatro agrupamentos candidatos:

| Neurônios ocupados | Amostras |
| --- | --- |
| N1 e N3, ligados por N2 | 4, 6, 7, 9, 12, 16, 19 |
| N6, N7 e N8, com ligação por N5 | 1, 3, 8, 10, 11, 15, 17, 18, 20 |
| N4 | 2, 14 |
| N9 | 5, 13 |

Esse corte descreve a estrutura do mapa. A amostra pequena e a ausência de rótulos deixam em aberto a confirmação dos grupos fora da base observada.

T1 representa o empate no menor erro de treino. Para a recomendação, os cinco modelos também empataram em EMQ de teste (0,112789), variância (0,001334) e erro topográfico (5% no treino e 20% no teste). T1 é uma escolha operacional pelo identificador, sem evidência de vantagem em generalização. A estimativa no teste descreve somente cinco amostras.

A MLP 3–10–1 do [TP001](../01_mlp_backpropagation/) aprende com alvos de energia e usa retropropagação para prever uma variável contínua. A SOM aprende protótipos 4D por competição e cooperação e organiza padrões semelhantes em uma grade. A MLP é apropriada quando há alvos numéricos para prever. A SOM permite explorar agrupamentos e relações de vizinhança quando o conjunto carece de rótulos.
