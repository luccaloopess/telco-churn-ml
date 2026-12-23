# Model Card: previsão de churn em telecomunicações

## Resumo

O modelo estima a probabilidade de um cliente cancelar o serviço e indica quem a equipe de retenção deve abordar. No conjunto de teste, encontra **90,1% dos clientes que cancelam** abordando 53,9% da base, com AUC-ROC de **0,842**.

Três pontos exigem atenção antes do uso:

- **Mais da metade dos clientes abordados não cancelaria** (precisão de 44,3%). É uma escolha deliberada, explicada em [Limiar de decisão](#limiar-de-decisão).
- **O limiar depende de uma premissa de custo hipotética**, que precisa ser trocada pelos custos reais da operadora.
- **O desempenho varia entre grupos de clientes**, principalmente entre idosos e não idosos.

## Detalhes do modelo

| Campo | Valor |
|---|---|
| Nome e versão | Telco Churn, 1.0.0 |
| Data | Dezembro de 2026 |
| Responsável | Lucca Costa (Tech Challenge Fase 1, Pós Tech FIAP, Machine Learning Engineering) |
| Algoritmo | Regressão logística (Scikit-Learn), regularização L2 com `C=1.0`, sem ponderação de classes |
| Entrada | 19 atributos do cliente, no formato bruto do dataset |
| Saída | Probabilidade de churn (0 a 1) e decisão de abordagem no limiar de 0,16 |
| Artefato | `models/champion.joblib`, com pré-processamento e modelo em um único pipeline |
| Reprodução | `python -m src.train`, com seed fixa (42) |

**Pré-processamento:** conversão numérica, imputação pela mediana e padronização nas variáveis numéricas; imputação pela moda e one-hot encoding nas categóricas.

**Por que regressão logística:** Random Forest, rede neural (MLP) e gradient boosting foram avaliados com o mesmo protocolo, e nenhum trouxe ganho relevante. Com desempenho equivalente, foi escolhido o modelo mais simples, mais barato e mais fácil de explicar.

## Uso pretendido

- **Decisão apoiada:** quais clientes priorizar em uma ação de retenção.
- **Usuários:** equipe de retenção e CRM da operadora.
- **Forma de uso:** consulta individual pela API ou pontuação periódica da base. Se a equipe não puder abordar todos os indicados, deve começar pelas maiores probabilidades.

### Usos fora do escopo

- Negar serviço, aumentar preço ou aplicar qualquer medida que prejudique o cliente.
- Decidir de forma totalmente automática, sem revisão humana.
- Concluir **por que** um cliente cancela. O modelo identifica associações, não causas.
- Aplicar a outra operadora, país ou segmento sem nova validação.

## Dados

- **Origem:** Telco Customer Churn (IBM, disponível no Kaggle), um dataset público de demonstração sobre uma operadora fictícia.
- **Volume:** 7.043 clientes, dos quais 26,5% cancelaram.
- **Divisão:** 5.634 clientes para treino e 1.409 para teste, com a mesma proporção de churn nos dois.
- **Valores ausentes:** 11 clientes sem `TotalCharges`, todos com zero meses de contrato.

O modelo e o limiar foram escolhidos apenas com o treino, por validação cruzada de 5 folds. O teste foi reservado para a avaliação final e não influenciou nenhuma decisão.

## Desempenho

### Comparação entre modelos (validação cruzada no treino)

| Modelo | AUC-ROC | PR-AUC | Recall com 55,1% da base abordada |
|---|---|---|---|
| Regra de negócio: contrato mensal | 0,729 ± 0,003 | 0,409 ± 0,002 | 88,7% |
| **Regressão logística (escolhido)** | **0,846 ± 0,014** | **0,661 ± 0,022** | **91,2%** |
| Random Forest otimizado | 0,849 ± 0,012 | 0,666 ± 0,023 | 90,9% |
| MLP otimizado | 0,845 ± 0,013 | 0,659 ± 0,019 | 90,6% |
| Gradient boosting otimizado | 0,850 ± 0,013 | 0,669 ± 0,024 | 90,8% |

A última coluna compara todos com o mesmo número de contatos que a regra de negócio faria. A tabela completa está em [`resultados_experimentos.csv`](resultados_experimentos.csv).

### Modelo escolhido no conjunto de teste

| Métrica | Limiar 0,16 (adotado) | Limiar 0,50 (padrão) |
|---|---|---|
| AUC-ROC | 0,842 (IC 95%: 0,819 a 0,862) | igual, não depende do limiar |
| PR-AUC | 0,633 | igual, não depende do limiar |
| Recall | 90,1% | 55,9% |
| Precisão | 44,3% | 65,7% |
| F1 | 0,594 | 0,604 |
| Base abordada | 53,9% | 22,6% |
| Churners não encontrados | 37 de 374 | 165 de 374 |

O AUC-ROC do teste é compatível com o da validação, sem sinal de sobreajuste. Com o mesmo número de contatos da regra do contrato mensal, o modelo encontra 90,9% dos churners do teste, contra 88,0% da regra: um ganho real, mas modesto.

**Calibração:** as probabilidades são próximas das taxas observadas. No teste, a média prevista é de 26,8% e a taxa real é de 26,5%. No quinto de clientes com maior risco, são 66,0% previstos e 66,0% observados.

### Limiar de decisão

O limiar de 0,16 é o que minimiza o custo total na validação, supondo que **deixar escapar um churner custa 5 vezes o custo de abordar alguém que ficaria**. O primeiro erro perde um cliente; o segundo custa uma oferta.

Com essa premissa, o limiar de 0,16 tem custo 35% menor que o de 0,50 no teste. A precisão de 44,3% também deve ser comparada com a de uma abordagem ao acaso, que seria de 26,5%.

**A razão de 5 para 1 é hipotética.** Outros valores mudam o limiar ideal:

| Custo do churner perdido em relação à oferta | Limiar ideal | Base abordada |
|---|---|---|
| 2 vezes | 0,33 | 35,1% |
| 3 vezes | 0,28 | 39,4% |
| **5 vezes (adotado)** | **0,16** | **53,9%** |
| 10 vezes | 0,08 | 66,0% |

## Análise por grupos

Resultados no teste, no limiar de 0,16. "Abordados sem necessidade" é a fração dos clientes que não cancelariam e, mesmo assim, seriam abordados.

| Grupo | Clientes | Taxa de churn | AUC-ROC | Abordados | Recall | Abordados sem necessidade |
|---|---|---|---|---|---|---|
| Mulheres | 687 | 28,1% | 0,838 | 54,0% | 88,1% | 40,7% |
| Homens | 722 | 25,1% | 0,847 | 53,9% | 92,3% | 41,0% |
| Não idosos | 1.187 | 23,3% | 0,842 | 49,1% | 87,3% | 37,5% |
| **Idosos** | 222 | 44,1% | **0,784** | **79,7%** | 98,0% | **65,3%** |
| Sem parceiro | 736 | 33,7% | 0,815 | 66,7% | 93,5% | 53,1% |
| Com parceiro | 673 | 18,7% | 0,855 | 40,0% | 83,3% | 30,0% |
| Sem dependentes | 978 | 31,0% | 0,826 | 63,9% | 93,1% | 50,8% |
| **Com dependentes** | 431 | 16,5% | 0,854 | 31,3% | **77,5%** | 22,2% |

- **Gênero:** sem disparidade relevante.
- **Idosos:** são abordados com muito mais frequência, inclusive quando não cancelariam, e o modelo os ordena pior por risco.
- **Clientes com dependentes ou parceiro:** o modelo deixa escapar mais churners, que ficam sem a oferta de retenção.

As diferenças acompanham as taxas reais de churn de cada grupo. Os grupos menores também têm resultados mais incertos: são 98 churners entre os idosos e 71 entre os clientes com dependentes.

### E se o modelo não usasse gênero e idade?

O modelo foi testado sem `gender` e `SeniorCitizen`, com validação cruzada repetida no treino:

| Métrica | Com os atributos (atual) | Sem os atributos |
|---|---|---|
| AUC-ROC | 0,845 | 0,846 |
| Recall | 90,4% | 90,4% |
| Idosos abordados sem necessidade | 62,5% | 60,0% |
| Não idosos abordados sem necessidade | 37,4% | 37,8% |

O desempenho não muda, e a diferença entre idosos e não idosos diminui pouco. Outras variáveis carregam boa parte da mesma informação, então retirar os atributos não resolve a disparidade. Eles foram mantidos nesta versão, mas podem ser retirados sem perda de desempenho se a operadora preferir coletar menos dados pessoais.

**Recomendação:** acompanhar essas métricas por grupo em produção e reavaliar o limiar se as diferenças se confirmarem com mais dados.

## Limitações

- **Dados fictícios e estáticos:** o desempenho em uma operadora real pode ser diferente.
- **Sem dimensão temporal:** o dataset é uma fotografia única. Não foi possível testar o modelo em um período posterior ao do treino, nem medir com quanta antecedência ele prevê o cancelamento.
- **Efeito da ação não medido:** prever o churn não prova que a oferta o evita. Isso exige um grupo de controle.
- **Informação limitada:** quatro tipos de modelo chegaram a resultados parecidos, o que sugere que o limite está nos dados. Faltam, por exemplo, histórico de uso, reclamações e chamados de suporte.
- **Categorias novas:** a API rejeita valores fora do contrato de entrada. Um novo plano ou forma de pagamento exige atualizar o contrato e retreinar o modelo.

## Privacidade e uso responsável

O dataset é fictício e não expõe pessoas reais. O identificador do cliente não é usado pelo modelo. Em um cenário real, seria necessário:

- definir a base legal para o tratamento dos dados, conforme a LGPD, e usar apenas os atributos necessários;
- informar os clientes e oferecer revisão, já que a LGPD prevê esse direito para decisões tomadas unicamente de forma automatizada;
- não registrar dados pessoais nos logs da API;
- adicionar autenticação à API, que esta versão não tem.

## Monitoramento recomendado

O monitoramento não faz parte desta versão. Em produção, recomenda-se acompanhar:

| O que | Como | Quando agir |
|---|---|---|
| Dados de entrada | Distribuição das variáveis em relação ao treino (PSI) | PSI a partir de 0,2: investigar |
| Desempenho | AUC-ROC, recall e precisão, quando o resultado real for conhecido | AUC-ROC abaixo de 0,82, o limite inferior do intervalo no teste |
| Grupos | Recall e abordagens sem necessidade por grupo | Aumento das diferenças registradas neste documento |
| Negócio | Retenção em relação ao grupo de controle e ROI da campanha | Sem ganho sobre o grupo de controle |
| Serviço | Latência, erros e disponibilidade da API | Conforme o nível de serviço acordado |

Os valores de alerta são pontos de partida e devem ser ajustados com dados de produção.

## Referências

- [ML Canvas](ml_canvas.md): problema, métricas de negócio e metas
- [Análise exploratória](../notebooks/01_eda.ipynb)
- [Baseline](../notebooks/02_baseline.ipynb)
- [Comparação de modelos, limiar e avaliação final](../notebooks/03_model_comparison.ipynb)
