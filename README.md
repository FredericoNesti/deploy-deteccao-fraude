# deploy-deteccao-fraude

O código de detecção de fraude está em [`projeto/`](projeto/README.md), incluindo
download do dataset do Kaggle, análise exploratória, treinamento orientado a objetos
e inferência. Consulte o README do projeto para instalação e execução.

Para treinar um YAML por vez sem iniciar a API, siga
[Treinamento offline](projeto/README.md#treinamento-offline), com os comandos para
ativar a `.venv`, executar os treinos e localizar os artefatos versionados.

## Testes automáticos a cada push

O [workflow de CI](.github/workflows/tests.yml) executa Ruff e toda a suíte em Python
3.11 e 3.12 a cada push em qualquer branch, em pull requests e por execução manual
no GitHub Actions. Inclui testes do contrato da API e inferência com uma fraude real
(`Class=1`) e uma transação não fraudulenta (`Class=0`) do dataset, reservadas fora
do treino. Veja [cobertura e execução local](projeto/README.md#testes-automáticos-no-github-actions).
