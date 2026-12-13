# Iris — dados originais da UCI

Obtidos em 12/11/2026, sem modificar o conteúdo dos arquivos.

- Página: https://archive.ics.uci.edu/dataset/53/iris
- Download: https://archive.ics.uci.edu/static/public/53/iris.zip
- Referência: Fisher, R. (1936). Iris [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56C76
- Licença informada pela UCI: Creative Commons Attribution 4.0 (CC BY 4.0).
- `iris.data`: dados sem cabeçalho, separados por vírgulas.
- `iris.names`: documentação original fornecida pela UCI.

## Esquema e conferência

150 registros, quatro atributos numéricos em centímetros e uma classe.
Ordem das colunas: comprimento da sépala, largura da sépala, comprimento da pétala,
largura da pétala e espécie. Classes: Iris-setosa, Iris-versicolor e Iris-virginica,
com 50 registros cada. Não foram encontrados valores ausentes, não finitos ou
medidas não positivas. Há três registros duplicados exatos além das primeiras ocorrências; todos foram
preservados como parte do arquivo original, sem deduplicação automática.

A documentação da UCI registra discrepâncias nas amostras 35 e 38 em relação ao
artigo de Fisher. Utiliza-se aqui especificamente `iris.data`, preservado como
distribuído pela UCI, sem substituição por `bezdekIris.data` ou pela cópia do
Scikit-learn. Essas diferenças devem ser consideradas ao comparar resultados.

## Integridade (SHA-256)

- `iris.data`: `6f608b71a7317216319b4d27b4d9bc84e6abd734eda7872b71a458569e2656c0`
- `iris.names`: `71a09fb3ee237614cdb9c09d06e8ae1f610ce2a274c0d77272fea8a233e5eea3`
