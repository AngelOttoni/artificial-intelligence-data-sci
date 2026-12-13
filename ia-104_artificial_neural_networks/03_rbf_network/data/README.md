# Dados oficiais da IA-104

- `exemplo_rbf_treino.txt` é a cópia byte a byte da base indicada no enunciado. Contém 20 amostras, com três atributos e um alvo.
- `test_data.txt` contém as cinco linhas da Tabela 2 de TP003.pdf, na ordem publicada. Usa ponto decimal e quatro casas por valor.

Os TXT são locais e ignorados pelo Git, seguindo os trabalhos anteriores. Para reproduzir o teste a partir do enunciado, ajuste o caminho do PDF e execute nesta pasta:

```sh
pdftotext -layout /caminho/TP003.pdf - |
    awk '/^[[:space:]]+[1-5][[:space:]]+0,/ {gsub(/,/, "."); print $2,$3,$4,$5,$6}' |
    sed 's/ $//' > test_data.txt
```

O experimento confere SHA-256, dimensões e finitude dos dados. Os valores são usados na escala fornecida. A base de treino do TP003 coincide com as 20 amostras utilizadas no teste do TP001.
