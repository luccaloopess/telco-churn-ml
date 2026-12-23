# Telco Customer Churn

[![CI](https://github.com/luccaloopess/telco-churn-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/luccaloopess/telco-churn-ml/actions/workflows/ci.yml)

Modelo de Machine Learning que estima o risco de cancelamento (*churn*) de clientes de uma operadora de telecomunicações e indica quem a equipe de retenção deve abordar. O projeto vai da análise exploratória até uma API REST.

Tech Challenge da Fase 1 da Pós Tech FIAP em Machine Learning Engineering.

## Resultados

O modelo escolhido é uma **regressão logística**. No conjunto de teste, com 1.409 clientes que não participaram do treino:

| Métrica | Resultado |
|---|---|
| AUC-ROC | **0,842** |
| Churners encontrados (recall) | **90,1%**, abordando 53,9% da base |
| Precisão | 44,3%, contra 26,5% de uma abordagem ao acaso |
| Recall com o mesmo número de contatos da regra "contrato mensal" | 90,9%, contra 88,0% da regra |

Random Forest, rede neural (MLP) e gradient boosting foram comparados com o mesmo protocolo e não trouxeram ganho relevante. Com desempenho equivalente, ficou o modelo mais simples e mais fácil de explicar.

O modelo aborda bastante gente de propósito: supõe-se que perder um cliente custe 5 vezes uma oferta de retenção. Essa premissa é hipotética. Ela, as limitações e as diferenças entre grupos de clientes estão no [Model Card](docs/model_card.md).

## Instalação

O projeto foi desenvolvido e testado com **Python 3.14**.

```bash
git clone https://github.com/luccaloopess/telco-churn-ml.git
cd telco-churn-ml
```

**Windows (PowerShell)**

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Linux ou macOS**

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Os comandos seguintes supõem o ambiente virtual ativo e o terminal na raiz do projeto.

## Rodar a API

O modelo treinado já vem no repositório, então a API funciona sem baixar o dataset:

```bash
python -m uvicorn src.api.main:app
```

Abra <http://127.0.0.1:8000/docs> para testar pelo navegador: em `POST /predict`, clique em **Try it out** e em **Execute**. O exemplo já vem preenchido. Para encerrar a API, use `Ctrl+C`.

| Endpoint | Função |
|---|---|
| `GET /health` | Verifica se a API está no ar |
| `POST /predict` | Recebe os dados de um cliente e devolve a propensão de churn |

### Exemplo de chamada

Com a API no ar, em outro terminal:

**PowerShell**

```powershell
$cliente = @'
{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
  "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
  "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
  "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 70.7, "TotalCharges": 151.65
}
'@
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body $cliente
```

**Linux ou macOS**

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 70.7, "TotalCharges": 151.65
  }'
```

Resposta (probabilidade arredondada aqui):

```json
{"churn_probability": 0.692, "churn": true, "threshold": 0.16}
```

- `churn_probability`: probabilidade estimada de cancelamento.
- `churn`: `true` quando a probabilidade atinge o limiar, ou seja, o cliente é indicado para retenção.
- `threshold`: limiar de decisão usado.

`TotalCharges` é opcional, porque clientes novos podem não ter cobrança acumulada. Campos faltando, campos extras e valores inválidos são recusados com erro 422.

## Rodar com Docker

Alternativa à instalação local: exige apenas o Docker em execução.

```bash
docker build -t telco-churn-api .
docker run --rm -p 8000:8000 telco-churn-api
```

A API fica disponível em <http://127.0.0.1:8000/docs>, como na instalação local.

A mesma imagem foi implantada na AWS, em uma máquina EC2, como demonstração temporária. O passo a passo e as limitações estão em [Arquitetura](docs/architecture.md#demonstração-na-aws).

## Rodar os testes

```bash
python -m pytest
```

Os testes cobrem pré-processamento, treino, predição e API. Usam dados sintéticos, portanto não precisam do dataset. O GitHub Actions roda a mesma suíte a cada pull request e a cada push na `main`.

## Reproduzir o treino

1. Baixe o dataset [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) no Kaggle.
2. Extraia o arquivo para `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`, mantendo o nome.
3. Treine o modelo:

```bash
python -m src.train
```

O comando mostra as métricas no teste e regrava `models/champion.joblib`. As seeds são fixas, então o AUC-ROC deve ficar em 0,842.

### Notebooks

Para acompanhar a análise, abra os notebooks nesta ordem, com o dataset já baixado para executá-los:

1. [`01_eda.ipynb`](notebooks/01_eda.ipynb): exploração dos dados e decisões de preparação.
2. [`02_baseline.ipynb`](notebooks/02_baseline.ipynb): referências simples e regressão logística.
3. [`03_model_comparison.ipynb`](notebooks/03_model_comparison.ipynb): comparação dos modelos, escolha do campeão, limiar e avaliação final. Leva alguns minutos para rodar.

O notebook 03 também registra os experimentos no MLflow, em um banco local que não vai para o Git. Depois de executá-lo, veja os registros com:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

O resumo dos experimentos está versionado em [`docs/resultados_experimentos.csv`](docs/resultados_experimentos.csv).

## Estrutura do projeto

```text
├── .github/workflows/    CI: testes automáticos
├── data/                 Dataset (não versionado)
├── docs/                 ML Canvas, Model Card, arquitetura e resultados dos experimentos
├── models/               Modelo treinado (champion.joblib)
├── notebooks/            Experimentação: EDA, baseline e comparação de modelos
├── src/
│   ├── api/              API FastAPI: endpoints e contrato de entrada e saída
│   ├── config.py         Caminhos, colunas, seed e limiar de decisão
│   ├── data_loader.py    Leitura e validação do dataset
│   ├── preprocessing.py  Pipeline de pré-processamento
│   ├── train.py          Treino do modelo campeão
│   ├── evaluate.py       Métricas de avaliação
│   └── predict.py        Carga do modelo e predição
├── tests/                Testes com pytest
├── Dockerfile            Imagem da API
├── requirements-api.txt  Dependências mínimas da API
└── requirements.txt      Ambiente completo de desenvolvimento
```

O pré-processamento e o modelo são salvos em um único pipeline. Assim, a API aplica aos dados recebidos exatamente o mesmo tratamento usado no treino.

## Documentação

- [ML Canvas](docs/ml_canvas.md): problema, stakeholders, métricas de negócio e metas.
- [Model Card](docs/model_card.md): desempenho, limitações, vieses e uso responsável.
- [Arquitetura](docs/architecture.md): fluxos de treino e predição, decisões técnicas e implantação.

## Autoria

Lucca Costa
