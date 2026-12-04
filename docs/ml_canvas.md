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

**Disponibilidade no momento da decisão:** todas as features são atributos cadastrais e de faturamento que já existem quando o cliente é pontuado. Nenhuma delas é registrada depois do cancelamento, o que evita vazamento de alvo (*target leakage*). O `customerID` é excluído por ser apenas um identificador.

## Métricas de negócio
- Taxa de churn mensal (redução em relação ao cenário sem modelo).
- Clientes em risco efetivamente retidos nas campanhas.
- Custo da campanha versus receita retida: contatar um falso positivo tem custo, deixar passar um churner custa o cliente.
- **ROI da campanha:** ROI = (receita retida incremental − custo total da campanha) / custo total da campanha. A receita incremental é a dos clientes que ficaram **por causa** da ação, e não a de todos os que ficaram.

**Medição do efeito causal:** prever churn não prova que a ação de retenção evita o cancelamento. Em produção, o efeito deve ser medido com um **grupo de controle**: uma parte dos clientes de alto risco não recebe a ação, e a diferença de churn entre os grupos estima o ganho real da campanha.

## Baseline de negócio
Antes de justificar o modelo, ele deve ser comparado com uma regra simples, sem ML, que a operadora poderia aplicar hoje:

- **Regra de referência:** abordar todos os clientes com contrato mensal (`Contract = Month-to-month`), o segmento com maior taxa de churn identificado na EDA.
- **Critério:** o modelo só se justifica se, para a mesma capacidade de contato, encontrar mais churners do que a regra (maior recall e precisão no mesmo volume de clientes abordados), considerando o custo de manter o modelo.

## Métricas técnicas e metas
- **Métrica principal:** AUC-ROC (qualidade do ranqueamento, independe do ponto de corte).
- **Métrica complementar:** PR-AUC (área sob a curva precisão-recall), mais sensível ao desempenho na classe minoritária.
- **Métricas de apoio:** F1, recall e precisão da classe churn, por causa do desbalanceamento.
- **Limiar de decisão:** escolhido na validação cruzada, a partir do custo relativo de falsos positivos e falsos negativos, e **nunca** ajustado no conjunto de teste.
- **Meta:** o modelo campeão deve superar o baseline de Regressão Logística de forma consistente na validação cruzada (média e desvio-padrão entre os folds). Metas numéricas serão fixadas após a execução do baseline.

## Avaliação offline
Divisão treino/teste estratificada com seed fixa e validação cruzada estratificada. Comparação entre Regressão Logística (baseline), Random Forest e MLPClassifier com as mesmas métricas e o mesmo protocolo. O conjunto de teste só é usado na avaliação final.

## Inferência (online ou batch)
- **Online (exigência do projeto):** API REST com FastAPI, endpoints `/health` e `/predict`, que recebe os dados de um cliente e retorna a propensão de churn. Atende consultas pontuais, como um atendente verificando o risco de um cliente durante uma ligação.
- **Batch (uso natural do negócio):** a decisão de retenção não exige resposta imediata, e o fluxo típico é pontuar a base inteira periodicamente e entregar ao time de retenção um ranking de clientes por risco. O mesmo pipeline salvo atende os dois modos.

## Feedback
O rótulo real chega com atraso: só se sabe se um cliente cancelou ao fim do período observado. Em produção, o resultado de cada cliente pontuado (cancelou ou não, e se recebeu ação de retenção) deve ser registrado e associado à previsão feita, para medir o desempenho real do modelo, alimentar o retreino e calcular o efeito da campanha contra o grupo de controle.

## Monitoramento e retreino
Fora do escopo desta fase, mas recomendado em produção: acompanhar a distribuição das features (*data drift*) e a taxa de churn real, e retreinar periodicamente ou quando houver queda de desempenho.

## Riscos e restrições
- Dataset estático e de origem pública, que pode não refletir a operadora real.
- Classes desbalanceadas, o que pode inflar a acurácia sem detectar churners.
- Possíveis vieses em atributos demográficos (gênero, idoso) e uso responsável dessas variáveis. Remover esses atributos não elimina o viés, porque outras variáveis podem funcionar como *proxies* deles.
- O modelo indica correlação, não causa: um fator associado ao churn não prova que agir sobre ele evita o cancelamento.
- Dados pessoais de clientes exigem atenção à LGPD em um cenário real.
