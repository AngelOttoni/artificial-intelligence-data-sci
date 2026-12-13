# Dados oficiais da IA-104

- `exemplo_kohonen_treino.txt` é uma cópia byte a byte do arquivo fornecido pelo professor da disciplina. Contém 20 amostras com quatro atributos.
- `test_data.txt` contém as cinco linhas da Tabela 2 de TP002.pdf, na ordem publicada. Usa ponto decimal e preserva as quatro casas do PDF.

Os dois arquivos TXT são locais e ignorados pelo Git, seguindo o TP001. Em outra cópia do repositório, obtenha a base de treino com o professor e copie o arquivo sem alterar suas quebras de linha. Para gerar o arquivo de teste nesta pasta, ajuste o caminho do PDF e execute:

```sh
pdftotext -layout /caminho/TP002.pdf - |
    awk '/^[[:space:]]+[1-5][[:space:]]+0,/ {gsub(/,/, "."); print $2,$3,$4,$5}' > test_data.txt
```

O experimento confere os hashes SHA-256 e o formato das matrizes. Os valores são usados na escala fornecida.
