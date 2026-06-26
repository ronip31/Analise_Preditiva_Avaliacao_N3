# Alunos: Alberto Zilio, Lucas Steffens, Roni Pereira

# Modelagem Preditiva da Temperatura do Óleo Hidráulico

Projeto acadêmico desenvolvido para análise, pré-processamento, treinamento, avaliação e deploy de modelos de Machine Learning aplicados ao monitoramento da temperatura do óleo hidráulico de uma unidade hidráulica.

O objetivo principal é utilizar dados históricos de temperatura para classificar a condição futura do óleo hidráulico em faixas de operação, auxiliando na identificação de situações normais, de atenção ou críticas.

---

## 1. Domínio do Problema

O domínio escolhido é o **monitoramento da temperatura do óleo hidráulico de uma unidade hidráulica**, com foco em avaliar se o óleo está operando dentro de uma faixa segura ou se apresenta risco de degradação por excesso de temperatura.

Em sistemas hidráulicos industriais, a temperatura do óleo é uma variável importante, pois temperaturas elevadas podem comprometer a viscosidade, reduzir a eficiência do sistema, acelerar a degradação do fluido e aumentar o risco de falhas mecânicas.

O problema foi tratado como uma tarefa de **classificação**, na qual o modelo busca classificar a condição futura da temperatura em três categorias:

- `normal`;
- `atencao`;
- `critico`.

---

## 2. Origem dos Dados

Os dados utilizados no projeto estão disponíveis no repositório:

```text
https://github.com/zilioalberto/pre-processamento_atividade_02-N2
```

A base principal utilizada no notebook possui colunas semelhantes a:

```text
id
identificador_dado
value
value_float
descricao_dado
display_name
browse_name
timestamp
created_at
updated_at
coletor_id
empresa_id
template_id
```

A coluna principal utilizada como valor de temperatura é:

```text
value_float
```

Como a base pode apresentar números no padrão brasileiro, por exemplo `39,50`, o notebook realiza a conversão para o formato numérico aceito pelo Python, por exemplo `39.50`.

---

## 3. Pipeline de Dados

O pipeline de dados descreve o fluxo completo desde a origem dos dados até o treinamento, avaliação e deploy do modelo.

### 3.1 Coleta dos Dados

Os dados representam leituras de temperatura coletadas de uma unidade hidráulica.

Cada registro contém informações como:

- identificador do dado;
- valor da leitura;
- descrição do dado;
- nome do sensor;
- data e hora da leitura;
- identificadores de coletor, empresa e template.

### 3.2 Carregamento da Base

O notebook realiza o carregamento automático da base a partir do repositório GitHub.

São suportados arquivos nos formatos:

- `.xlsx`;
- `.xls`;
- `.csv`;
- `.parquet`.

Caso o arquivo não seja localizado automaticamente, também é possível fazer upload manual no Google Colab.

### 3.3 Padronização das Colunas

Os nomes das colunas são padronizados para evitar problemas durante o processamento.

Exemplo:

```python
dados.columns = (
    dados.columns
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)
```

Essa etapa garante que colunas como `value_float`, `timestamp`, `display_name` e `browse_name` sejam acessadas de forma consistente.

### 3.4 Conversão Numérica da Temperatura

A coluna `value_float` pode estar no formato brasileiro, utilizando vírgula como separador decimal.

Exemplos:

```text
39,50
37,5
```

Esses valores são convertidos para:

```text
39.50
37.5
```

Essa conversão é necessária para que os algoritmos de Machine Learning consigam interpretar os valores como números.

### 3.5 Tratamento Temporal

A coluna `timestamp` é convertida para data e hora.

Em seguida, a base é ordenada temporalmente, pois o objetivo do modelo é prever a condição da próxima leitura de temperatura.

### 3.6 Filtragem do Sensor

Quando necessário, o notebook filtra os registros relacionados ao sensor de temperatura:

```text
Status_Temperatura_UH_Prensa
```

Esse filtro evita que dados de outros sensores sejam usados incorretamente no treinamento.

### 3.7 Engenharia de Atributos

Foram criadas variáveis derivadas para melhorar a capacidade de aprendizado dos modelos.

Entre elas:

- temperatura atual;
- temperatura anterior;
- média móvel de 3 leituras;
- média móvel de 5 leituras;
- desvio padrão móvel;
- diferença em relação à leitura anterior;
- hora;
- dia da semana;
- mês.

Esses atributos ajudam o modelo a identificar tendências, variações e padrões temporais.

### 3.8 Criação da Variável Alvo

A variável alvo representa a condição da próxima leitura de temperatura.

Inicialmente, foi utilizada uma regra de domínio:

- abaixo de 50 °C: `normal`;
- de 50 °C até abaixo de 60 °C: `atencao`;
- 60 °C ou mais: `critico`.

Caso os limites fixos gerem apenas uma classe, por exemplo apenas `normal`, o notebook utiliza uma classificação por quantis para permitir a comparação acadêmica dos modelos.

Nesse caso, a distribuição da temperatura é dividida em três faixas:

- menores temperaturas: `normal`;
- temperaturas intermediárias: `atencao`;
- maiores temperaturas: `critico`.

### 3.9 Separação em Treino e Teste

A base é separada em:

- 80% para treinamento;
- 20% para teste.

Sempre que possível, é utilizado o parâmetro `stratify` para manter a proporção das classes nos conjuntos de treino e teste.

### 3.10 Pré-processamento

O pré-processamento é realizado dentro de um `Pipeline` do Scikit-learn.

Para variáveis numéricas:

- preenchimento de valores ausentes com a mediana;
- padronização com `StandardScaler`.

Para variáveis categóricas:

- preenchimento de valores ausentes com `desconhecido`;
- transformação com `OneHotEncoder`.

---

## 4. Modelos Utilizados

Foram treinados e comparados três algoritmos de classificação.

### 4.1 Regressão Logística

Modelo linear utilizado como referência inicial.

É simples, interpretável e adequado para problemas de classificação.

### 4.2 Random Forest

Modelo baseado em múltiplas árvores de decisão.

Possui boa capacidade de capturar relações não lineares e costuma apresentar bom desempenho em bases tabulares.

### 4.3 KNN

O K-Nearest Neighbors classifica uma amostra com base nas amostras mais próximas.

É um algoritmo simples e útil para comparação, porém pode ser sensível à escala dos dados.

---

## 5. Métricas de Avaliação

As métricas escolhidas para avaliar os modelos foram:

### 5.1 Acurácia

Indica a proporção total de acertos do modelo.

É uma métrica simples de interpretar, mas pode ser limitada quando as classes estão desbalanceadas.

### 5.2 Precisão Macro

Mede, em média, quantas previsões positivas de cada classe estavam corretas.

A versão macro calcula a métrica separadamente para cada classe e depois tira a média, dando o mesmo peso para todas as classes.

### 5.3 Recall Macro

Mede a capacidade do modelo de encontrar corretamente os exemplos reais de cada classe.

É importante para avaliar se o modelo consegue identificar corretamente situações de atenção e críticas.

### 5.4 F1-score Macro

É a média harmônica entre precisão e recall.

A versão macro considera todas as classes com o mesmo peso, sendo útil quando o objetivo é avaliar o desempenho geral do modelo em todas as categorias.

---

## 6. Resultado do Treinamento e Teste

O notebook executa o treinamento dos três modelos e gera uma tabela comparativa com as métricas:

```text
algoritmo
acuracia
precisao_macro
recall_macro
f1_macro
```

Além da tabela, também são gerados:

- relatório de classificação;
- matriz de confusão;
- comparação entre os algoritmos;
- seleção automática do melhor modelo com base no `f1_macro`.

O melhor modelo é selecionado pelo maior valor de `f1_macro`, pois essa métrica equilibra precisão e recall e considera todas as classes de forma equivalente.

---

## 7. Deploy do Modelo

Após o treinamento, o melhor modelo é salvo em dois formatos:

```text
modelo_temperatura_oleo_hidraulico.joblib
modelo_temperatura_oleo_hidraulico.pkl
```

Esses arquivos podem ser reutilizados posteriormente em outro ambiente Python para realizar novas previsões.

O deploy salva o `Pipeline` completo, incluindo:

- tratamento de valores ausentes;
- padronização;
- encoding de variáveis categóricas;
- algoritmo treinado.

Exemplo de carregamento do modelo salvo:

```python
import joblib

modelo = joblib.load("modelo_temperatura_oleo_hidraulico.joblib")
predicoes = modelo.predict(novos_dados)
```

---

## 8. Como Executar o Projeto no Google Colab

### Passo 1 — Abrir o notebook

Abra o arquivo:

```text
Modelagem_Temperatura_Oleo_Hidraulico_Colab_AJUSTADO.ipynb
```

no Google Colab.

### Passo 2 — Executar as células em ordem

Execute todas as células sequencialmente.

O notebook irá:

1. importar as bibliotecas;
2. clonar o repositório;
3. carregar a base;
4. converter a coluna `value_float`;
5. ordenar os dados por `timestamp`;
6. criar atributos derivados;
7. criar a variável alvo;
8. treinar os modelos;
9. calcular as métricas;
10. salvar o melhor modelo em `.joblib` e `.pkl`.

### Passo 3 — Baixar os modelos treinados

Ao final da execução, o notebook disponibiliza os arquivos de deploy para download.

---

## 9. Requisitos

As principais bibliotecas utilizadas são:

```text
pandas
numpy
matplotlib
scikit-learn
joblib
openpyxl
```

No Google Colab, grande parte dessas bibliotecas já está instalada.

Caso seja necessário instalar manualmente:

```python
!pip install pandas numpy matplotlib scikit-learn joblib openpyxl
```

---

## 10. Observações Importantes

A base analisada pode conter temperaturas em uma faixa considerada normal, como valores próximos de `39,50`.

Quando isso acontece, a classificação por limites fixos pode gerar apenas a classe `normal`, impossibilitando o treinamento de algoritmos de classificação.

Para fins acadêmicos, o notebook possui uma alternativa por quantis, permitindo dividir a base em três grupos e realizar a comparação entre os algoritmos.

Em um cenário real de produção, o ideal é utilizar limites técnicos definidos por especialistas de manutenção, fabricantes dos equipamentos ou normas internas da operação industrial.

---

## 11. Conclusão

O projeto demonstra um fluxo completo de Machine Learning aplicado ao monitoramento de temperatura de óleo hidráulico.

Foram contempladas as etapas de:

- definição do domínio do problema;
- origem e preparação dos dados;
- construção do pipeline;
- treinamento de três modelos;
- avaliação por métricas de desempenho;
- seleção do melhor modelo;
- deploy com Pickle e Joblib.

Esse processo permite transformar dados históricos de temperatura em uma solução analítica capaz de apoiar decisões relacionadas à manutenção, operação e prevenção de falhas em sistemas hidráulicos industriais.
