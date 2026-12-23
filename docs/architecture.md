# Arquitetura

O projeto tem dois fluxos, treino e predição, ligados por um único arquivo: `models/champion.joblib`. O treino gera o arquivo, e a API apenas o carrega. Por isso a API não precisa do dataset nem das ferramentas de experimentação.

## Treino

```mermaid
flowchart LR
    A[Dataset CSV] --> B[data_loader.py<br/>lê e valida as colunas]
    B --> C[train.py<br/>separa treino e teste]
    P[preprocessing.py<br/>pré-processamento] --> C
    C --> D[evaluate.py<br/>métricas no teste]
    C --> E[(champion.joblib)]
```

Executado com `python -m src.train`. A seed é fixa, então o resultado é reproduzível.

## Predição

```mermaid
flowchart LR
    U[Cliente HTTP] -->|POST /predict| S[schemas.py<br/>valida a entrada]
    S -->|inválida| X[Erro 422]
    S -->|válida| P[predict.py<br/>aplica o pipeline]
    M[(champion.joblib)] --> P
    P --> R[Probabilidade,<br/>decisão e limiar]
```

O modelo é carregado na primeira predição e reaproveitado nas seguintes. Se o arquivo não existir, `/predict` responde com erro 503 e `/health` continua no ar.

## Responsabilidade de cada parte

| Parte | Responsabilidade |
|---|---|
| `notebooks/` | Experimentação e justificativa das decisões. A API não depende deles |
| `src/config.py` | Caminhos, colunas, seed e limiar de decisão, em um só lugar |
| `src/preprocessing.py` | Tratamento dos dados, usado no treino e na predição |
| `src/train.py`, `src/evaluate.py` | Treino do modelo escolhido e métricas |
| `src/predict.py` | Carga do modelo e predição, sem depender da API |
| `src/api/` | Endpoints e contrato de entrada e saída |
| `tests/` | Testes de todas as partes de `src/`, com dados sintéticos |

## Decisões

| Decisão | Motivo | Custo assumido |
|---|---|---|
| Salvar pré-processamento e modelo em um único pipeline | Treino e API aplicam exatamente o mesmo tratamento | O arquivo depende do código de `src/preprocessing.py` |
| Versionar o modelo no Git | O arquivo tem cerca de 9 KB, e a API funciona logo após o clone | Não serviria para modelos grandes, que pedem um registro de modelos |
| Fixar a versão do Scikit-Learn | O modelo é carregado na mesma versão em que foi salvo | Atualizar a biblioteca exige treinar de novo |
| Rejeitar entradas fora do contrato | Um erro claro é melhor que uma predição sobre dados inesperados | Um novo plano ou forma de pagamento exige atualizar o contrato |
| Devolver a probabilidade junto com a decisão | A equipe pode ordenar os clientes por risco quando a capacidade for limitada | Nenhum relevante |
| Separar `requirements-api.txt` de `requirements.txt` | A imagem Docker não carrega Jupyter, MLflow nem pytest | Dois arquivos de dependências para manter |

## Integração contínua

O GitHub Actions instala as dependências e roda os testes a cada pull request e a cada push na `main`. Os testes também carregam o `champion.joblib` versionado, o que acusa um modelo incompatível com o código. O CI não treina o modelo, porque o dataset não está no repositório, e não constrói a imagem Docker.

## Implantação

A API é empacotada em uma imagem Docker com Python 3.14, sem o dataset e sem privilégios de administrador. A imagem verifica a própria saúde pelo `/health`.

### Demonstração na AWS

Em 23/12/2026, a API foi implantada em uma máquina virtual EC2 do AWS Academy Learner Lab. Chamada pelo endereço público, ela devolveu para o cliente de exemplo do [README](../README.md#exemplo-de-chamada) a mesma probabilidade do ambiente local (0,692) e recusou uma entrada inválida com erro 422.

```mermaid
flowchart LR
    U[Navegador ou<br/>cliente HTTP] -->|HTTP, porta 8000| F[Grupo de segurança<br/>só IP autorizado]
    subgraph EC2[EC2 t3.micro]
        D[Contêiner Docker<br/>FastAPI + modelo]
    end
    F --> D
```

| Escolha | Motivo |
|---|---|
| EC2 com Docker | Usa a mesma imagem do ambiente local, com poucos serviços da AWS envolvidos |
| `t3.micro` (2 vCPUs, 1 GiB de memória) | Em teste local com o contêiner limitado a 600 MB e 1 CPU, a API usou cerca de 150 MB depois de 300 predições |
| Porta 8000 liberada só para um IP, sem SSH | A API não tem autenticação |

Para reproduzir, crie uma instância com Amazon Linux 2023 (x86) e IP público, libere a porta TCP 8000 só para o seu IP e informe este script em **Dados do usuário** (*User data*). Ele roda na primeira inicialização:

```bash
#!/bin/bash
set -eux
dnf install -y docker git
systemctl enable --now docker
git clone https://github.com/luccaloopess/telco-churn-ml.git /opt/telco-churn-ml
docker build -t telco-churn-api /opt/telco-churn-ml
docker run -d --restart unless-stopped --name telco-churn-api -p 8000:8000 telco-churn-api
```

Alguns minutos depois, a API responde em `http://<IP público>:8000/docs`.

O ambiente é temporário: o laboratório tem sessões de quatro horas e orçamento limitado, então não há um endereço permanente. Para avaliar o projeto, use a [execução com Docker](../README.md#rodar-com-docker).

### Antes de um uso em produção

A API não guarda estado, então a mesma imagem pode rodar em qualquer serviço de contêineres, com uma ou mais cópias. Antes de abri-la ao público, seria preciso adicionar:

- autenticação e limite de requisições;
- HTTPS, porque a demonstração usa HTTP, sem criptografia;
- logs sem dados pessoais e o monitoramento descrito no [Model Card](model_card.md#monitoramento-recomendado).

Como a decisão de retenção não exige resposta imediata, uma operadora também poderia pontuar a base inteira periodicamente, com o mesmo `predict.py`, sem passar pela API.
