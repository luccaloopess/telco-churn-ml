# ML Canvas

## Problema de negócio
Uma operadora de telecomunicações está perdendo clientes em ritmo acelerado (churn). Adquirir um cliente novo costuma custar mais do que reter um existente, então cada cancelamento evitável é receita perdida. Hoje a operadora só descobre o cancelamento depois que ele acontece.

## Proposta de valor
Identificar com antecedência os clientes com maior risco de cancelamento, para que o time de retenção atue antes da saída, priorizando quem tem mais chance de sair.

## Stakeholders
- **Diretoria:** patrocina o projeto e acompanha a taxa de churn e a receita retida.
- **Time de retenção/CRM:** usa a lista de clientes em risco para ações de contato e ofertas.
- **Marketing e produto:** usam os fatores associados ao churn para ajustar planos e contratos.
- **Time de dados/TI:** mantém o modelo e a API em operação.

## Decisões apoiadas pelo modelo
- Quais clientes abordar primeiro numa campanha de retenção, com capacidade limitada de contato.
- A quais clientes oferecer desconto, upgrade de plano ou migração de tipo de contrato.

O modelo apoia a decisão, não a substitui: a abordagem final é humana.

## Tarefa de ML
Classificação binária: o cliente vai cancelar (`Churn = Yes`) ou não.
A saída é a probabilidade de churn, que permite ranquear clientes e escolher um ponto de corte.

## Fontes de dados
Dataset público Telco Customer Churn (IBM, via Kaggle): cerca de 7 mil clientes e 21 colunas, em formato tabular. Classe positiva (churn) minoritária, em torno de um quarto dos clientes, portanto desbalanceada.

## Features
- **Perfil:** gênero, idoso, parceiro, dependentes.
- **Serviços contratados:** telefone, múltiplas linhas, internet, segurança online, backup, proteção de dispositivo, suporte técnico, streaming.
- **Conta:** tempo de casa (`tenure`), tipo de contrato, fatura digital, forma de pagamento, cobrança mensal e total.

## Métricas de negócio
- Taxa de churn mensal (redução em relação ao cenário sem modelo).
- Clientes em risco efetivamente retidos nas campanhas.
- Custo da campanha versus receita retida: contatar um falso positivo tem custo, deixar passar um churner custa o cliente.

## Métricas técnicas e metas
- **Métrica principal:** AUC-ROC (qualidade do ranqueamento, independe do ponto de corte).
- **Métricas de apoio:** F1, recall e precisão da classe churn, por causa do desbalanceamento.
- **Meta:** o modelo campeão deve superar o baseline de Regressão Logística de forma consistente na validação cruzada. Metas numéricas serão fixadas após a execução do baseline.

## Avaliação offline
Divisão treino/teste estratificada com seed fixa e validação cruzada estratificada. Comparação entre Regressão Logística (baseline), Random Forest e MLPClassifier com as mesmas métricas. O conjunto de teste só é usado na avaliação final.

## Inferência (online ou batch)
Online, via API REST (FastAPI), com os endpoints `/health` e `/predict`, que recebe os dados de um cliente e retorna a propensão de churn. O mesmo modelo poderia ser usado em lote para pontuar a base inteira.

## Monitoramento e retreino
Fora do escopo desta fase, mas recomendado em produção: acompanhar a distribuição das features e a taxa de churn real, e retreinar periodicamente ou quando houver queda de desempenho.

## Riscos e restrições
- Dataset estático e de origem pública, que pode não refletir a operadora real.
- Classes desbalanceadas, o que pode inflar a acurácia sem detectar churners.
- Possíveis vieses em atributos demográficos (gênero, idoso) e uso responsável dessas variáveis.
- O modelo indica correlação, não causa: um fator associado ao churn não prova que agir sobre ele evita o cancelamento.
- Dados pessoais de clientes exigem atenção à LGPD em um cenário real.
