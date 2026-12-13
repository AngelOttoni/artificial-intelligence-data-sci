# Dados oficiais da IA-104

Os dois arquivos TXT são locais e obrigatórios. Obtenha os originais com o professor.

- `training_data.txt` é uma cópia byte a byte de `exemplo_mpl_treino.txt` do grupo da disciplina (200 linhas). Preserve inclusive CRLF e a ausência de quebra de linha final.
- `test_data.txt` contém as 20 linhas da Tabela 2 de TP001.pdf, na ordem publicada. Remova o identificador, use ponto decimal, quatro casas, um espaço entre valores e LF ao fim de cada linha.

Ambos seguem a ordem `x1 x2 x3 target`, sem cabeçalho. Para reproduzir a extração com Poppler em um shell Unix, execute nesta pasta, ajustando o caminho do PDF.

```sh
pdftotext -layout TP001.pdf - | grep -E '^ +[0-9]+ +0,' | tr , . | xargs -n5 | cut -d' ' -f2- > test_data.txt
sha256sum training_data.txt test_data.txt
```

Os hashes SHA-256 esperados estão em `src/experiment.py` e `results/experiment_metadata.json`. Uma divergência interrompe a leitura. Confira a origem e as quebras de linha antes de prosseguir.
