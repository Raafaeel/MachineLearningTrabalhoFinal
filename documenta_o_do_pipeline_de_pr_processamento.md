# Documentação: Importação e Pré-processamento de Dados

Este documento descreve o funcionamento do script desenvolvido no Google Colab para preparar os dados da competição do Kaggle **"Ghouls, Goblins, and Ghosts... Boo!"**. O objetivo principal deste trecho é baixar os arquivos, carregá-los na memória e realizar o pré-processamento inicial para treinamento de modelos de Machine Learning.

---

## 1. Importação de Bibliotecas

No início do código, são importadas as ferramentas necessárias para manipulação de dados, acesso ao sistema operacional, download da base e modelagem:

* **`kagglehub`**: Utilizada para conectar-se à API do Kaggle e baixar automaticamente os arquivos da competição.
* **`os`**: Usada para navegar nos diretórios locais e montar os caminhos dos arquivos de forma dinâmica.
* **`pandas` e `numpy`**: Bibliotecas fundamentais para manipulação de tabelas (`DataFrames`) e operações matemáticas/matriciais.
* **`sklearn` (Scikit-Learn)**: Importa `cross_val_score`, `StratifiedKFold` e `RandomForestClassifier`, que serão utilizados nas etapas posteriores de validação e treinamento do modelo.

---

## 2. Download e Localização dos Arquivos

```python
path = kagglehub.competition_download('ghouls-goblins-and-ghosts-boo')
files = os.listdir(path)
```

* O script faz o download dos dados da competição diretamente para o ambiente de execução do Colab e armazena o diretório de destino na variável `path`.
* Em seguida, lista todos os arquivos disponíveis nessa pasta para verificar os nomes exatos (ex: se estão compactados em `.zip` ou descompactados em `.csv`).

---

## 3. Carregamento dos Conjuntos de Treino e Teste

```python
train_path = os.path.join(path, 'train.csv.zip') if 'train.csv.zip' in files else os.path.join(path, 'train.csv')
df_train = pd.read_csv(train_path)
```

* **Verificação Condicional:** O código verifica dinamicamente se os arquivos possuem a extensão `.csv.zip` ou apenas `.csv`, garantindo que o carregamento funcione independentemente do formato de entrega do Kaggle.
* **Leitura e Inspeção:** Os dados são carregados nas variáveis `df_train` (treino) e `df_test` (teste). Funções como `.head()` e `.shape` são usadas para visualizar as primeiras linhas e conferir as dimensões (linhas $\times$ colunas) de cada tabela.

---

## 4. Separação de Identificadores e Variável Alvo (Target)

Antes de transformar os dados, o script isola as colunas que não devem ser usadas como características (*features*) preditivas:

* **`test_ids`**: Armazena a coluna `id` do conjunto de teste para ser utilizada na geração do arquivo final de submissão.
* **`y_train`**: Isola a coluna `type` do conjunto de treino, que representa a classe que o modelo deverá aprender a prever (Ghoul, Goblin ou Ghost).
* **`X_train_raw` e `X_test_raw`**: Criados a partir da remoção das colunas `id` (em ambos) e `type` (apenas no treino), deixando apenas as variáveis explicativas.

---

## 5. Pré-processamento: One-Hot Encoding

```python
combined = pd.concat([X_train_raw, X_test_raw], axis=0)
combined = pd.get_dummies(combined, columns=['color'], drop_first=True)
```

* **Unificação Temporária:** Os conjuntos de treino e teste são empilhados verticalmente (`axis=0`) no DataFrame `combined`. Essa é uma boa prática para garantir que, caso alguma categoria exista apenas no treino ou apenas no teste, ambas as bases tenham exatamente as mesmas colunas após a transformação.
* **Codificação Categórica:** A função `pd.get_dummies()` transforma a coluna textual `color` em variáveis numéricas binárias (*One-Hot Encoding*). O parâmetro `drop_first=True` remove a primeira categoria gerada para evitar multicolinearidade (a chamada *Dummy Variable Trap*).

> **Atualização:** na etapa de modelagem (Seção 8), esta codificação foi substituída por um `OneHotEncoder` dentro de um `Pipeline` do scikit-learn. Assim, a codificação passa a ser ajustada apenas com os dados de treino de cada fold da validação cruzada, e categorias inéditas no teste são ignoradas (`handle_unknown='ignore'`) em vez de exigir a concatenação com o conjunto de teste.

---

## 6. Divisão Final para Modelagem

```python
X_train = combined.iloc[:len(df_train)]
X_test = combined.iloc[len(df_train):]
```

* Após a codificação da coluna `color`, o DataFrame `combined` é fatiado de volta ao seu estado original utilizando o tamanho de `df_train` como ponto de corte.
* O script finaliza imprimindo os novos formatos de `X_train` e `X_test` e exibindo uma prévia dos dados prontos para alimentar o algoritmo `RandomForestClassifier`.

---

## 7. Análise Exploratória dos Dados (EDA)

A EDA foi feita somente sobre o conjunto de treino (as estatísticas do teste foram apenas inspecionadas, sem uso no ajuste de nenhuma transformação). Cada análise termina com uma **decisão de modelagem**, que é retomada nas seções seguintes.

### 7.1 Visão geral e integridade

```python
print("Shape", df_train.shape)
print("\nTypes\n", df_train.dtypes)
print("\nNA Count", df_train.isna().sum())
df_train.describe()
```

* **Treino:** 371 exemplos e 7 colunas (`id`, quatro atributos numéricos, `color` e o alvo `type`).
* **Teste:** 529 exemplos e 6 colunas (as mesmas, sem `type`).
* **Valores ausentes:** nenhum, em nenhuma coluna, no treino e no teste.
* **`id`:** apenas identificador; não é usado como atributo nem como alvo.

**Decisão de modelagem:** como não há ausentes, nenhuma imputação foi necessária.

### 7.2 Dicionário de atributos

| Atributo | Tipo | Descrição | Ausentes (%) | Observações |
| -------- | ---- | --------- | ------------ | ----------- |
| id | int | Identificador numérico | 0 | Não usado na modelagem |
| bone_length | float | Tamanho médio dos ossos da criatura | 0 | Normalizado entre 0 e 1 |
| rotting_flesh | float | Percentual de carne em decomposição | 0 | Entre 0 e 1 |
| hair_length | float | Comprimento médio do cabelo | 0 | Normalizado entre 0 e 1 |
| has_soul | float | Percentual de alma presente na criatura | 0 | Entre 0 e 1 |
| color | categórico (texto) | Cor dominante da criatura | 0 | 6 categorias |
| type | categórico (texto) | Variável-alvo: Ghoul, Goblin ou Ghost | 0 | Presente apenas no treino |

### 7.3 Distribuição da variável-alvo

Complementando a visualização gráfica (`sns.countplot`), foi gerada uma tabela detalhada contendo a contagem absoluta e o percentual exato de cada classe no conjunto de treinamento:

| Classe | Quantidade | Percentual (%) |
| ------ | ---------- | -------------- |
| Ghoul | 129 | 34,77 |
| Goblin | 125 | 33,69 |
| Ghost | 117 | 31,54 |

Os números confirmam que o dataset possui um **bom equilíbrio entre as classes**, com diferenças mínimas entre a classe majoritária (*Ghoul*) e a minoritária (*Ghost*).

**Decisões de modelagem:**
* A acurácia, métrica oficial do desafio, é adequada, pois nenhuma classe domina o conjunto.
* Não foram necessárias técnicas agressivas de reamostragem (como *oversampling*, SMOTE ou subamostragem) nem pesos por classe neste momento.
* A validação cruzada é **estratificada**, para manter as proporções das classes em cada fold, o que importa em uma base tão pequena.

### 7.4 Atributos numéricos por classe

Para investigar o poder discriminativo das variáveis contínuas (`bone_length`, `rotting_flesh`, `hair_length` e `has_soul`), foram gerados:

* **Gráficos de densidade (KDE) por classe** (`sns.kdeplot` com `hue='type'` e `common_norm=False`), normalizando cada curva de forma independente para comparar o formato das distribuições e a sobreposição entre classes sem distorções causadas pelas pequenas diferenças de tamanho entre elas;
* **Boxplots por classe** (`sns.boxplot`), para comparar medianas, dispersão e valores extremos.

**Principais observações:**

* **`hair_length` e `has_soul`:** Apresentam a separação mais evidente entre as classes. Criaturas da classe *Ghost* concentram-se fortemente em valores mais baixos para ambos os atributos, enquanto *Ghoul* predomina nos valores mais elevados.
* **`bone_length`:** Também auxilia na distinção, mostrando que *Ghosts* tendem a ter ossos mais curtos em comparação aos *Ghouls*, com os *Goblins* ocupando uma faixa intermediária.
* **`rotting_flesh`:** Apresenta maior sobreposição entre as curvas, embora *Ghosts* demonstrem uma leve tendência a valores mais altos de decomposição em relação às demais criaturas.

**Decisões de modelagem:**
* Como os atributos numéricos demonstram padrões distintos e não lineares de separação entre as classes (com destaque para `hair_length` e `has_soul`), modelos baseados em árvores de decisão (como o *Random Forest*) são fortes candidatos para capturar essas fronteiras de decisão.
* A criação de atributos de interação (como proporções ou produtos entre `hair_length` e `has_soul`) pode ser explorada na etapa de *Feature Engineering*, além de antecipar possíveis confusões entre *Goblins* e as demais classes nas matrizes de confusão.

### 7.5 Escala e valores extremos

```python
for atributo in atributos:
    fora_intervalo = df_train[(df_train[atributo] < 0) | (df_train[atributo] > 1)]
    print(f"{atributo}: {len(fora_intervalo)} valores fora de [0, 1]")
```

* Todos os atributos numéricos estão no intervalo $[0, 1]$: nenhum valor fora dele foi encontrado.
* Os desvios-padrão são parecidos entre os atributos (de $0,133$ em `bone_length` a $0,176$ em `has_soul`).
* Os boxplots mostram alguns pontos extremos, mas nenhum valor impossível.

**Decisões de modelagem:**
* **Nenhum registro foi removido.** Com apenas 371 exemplos, cada linha removida é uma perda relevante, e os pontos extremos não representam erros de medição.
* Mesmo com os dados já em $[0, 1]$, os modelos sensíveis a escala (regressão logística, SVM, k-NN, redes neurais) recebem um `StandardScaler` dentro do pipeline, que centraliza e iguala a variância dos atributos. Para modelos de árvore, a escala não altera as divisões e foi dispensada.

---

## 8. Padrão Unificado de Avaliação (Protocolo)

Todas as técnicas são avaliadas pelo **mesmo protocolo**, com a mesma divisão dos dados, a mesma semente e a mesma métrica. Sem isso, a comparação entre técnicas não seria válida.

### 8.1 Dados de entrada e pré-processamento

```python
X = df_train.drop(columns=['id', 'type'])
y = df_train['type']
X_test = df_test.drop(columns=['id'])
test_ids = df_test['id']

def make_preprocessor(escalar=True, usar_color=True):
    transformadores = [('num', StandardScaler() if escalar else 'passthrough', NUMERICOS)]
    if usar_color:
        transformadores.append(('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICOS))
    return ColumnTransformer(transformadores, remainder='drop')
```

* `X` contém os dados **brutos**: nenhuma transformação é aplicada antes da validação cruzada.
* A padronização (`StandardScaler`) e a codificação de `color` (`OneHotEncoder`) ficam dentro de um `ColumnTransformer`, que é a primeira etapa do `Pipeline` de cada técnica.
* Os parâmetros `escalar` e `usar_color` permitem desligar a padronização (modelos de árvore) e testar os modelos com e sem o atributo `color`.

**Prevenção de vazamento de dados:** como o pré-processamento faz parte do `Pipeline`, a média, o desvio-padrão e as categorias são aprendidos **apenas com os dados de treino de cada fold** e depois aplicados ao fold de validação. Nenhuma informação da validação ou do teste do Kaggle participa do ajuste.

### 8.2 Validação cruzada aninhada

```python
SEED = 42
cv_externo = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
cv_interno = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
```

* **Validação externa (`cv_externo`):** 5 folds estratificados, repetidos 5 vezes com embaralhamentos diferentes, totalizando 25 estimativas de desempenho por técnica. É usada para **comparar as técnicas**.
* **Validação interna (`cv_interno`):** 5 folds estratificados, usados pelo `GridSearchCV` para **escolher os hiperparâmetros** de cada técnica dentro de cada fold externo.
* **Semente fixa (`SEED = 42`):** todas as técnicas são avaliadas exatamente nas mesmas divisões, e os resultados são reproduzíveis.

**Justificativas:**
* Com 371 exemplos, cada fold de validação tem cerca de 74 exemplos; um único acerto ou erro muda a acurácia em mais de 1 ponto percentual. As repetições reduzem essa variabilidade e permitem reportar média $\pm$ desvio-padrão confiáveis.
* Na validação aninhada, os dados usados para medir o desempenho nunca foram usados para escolher os hiperparâmetros. Assim, a acurácia reportada não fica otimista, e o ranking público do Kaggle nunca é usado para escolher hiperparâmetros.

### 8.3 Função de avaliação

```python
def avaliar(nome, estimador):
    res = cross_validate(estimador, X, y, cv=cv_externo, scoring='accuracy',
                         return_train_score=True, n_jobs=-1)
    ...
```

Para cada técnica, a função `avaliar` registra:

| Medida | Descrição |
| ------ | --------- |
| Treino (média) | Acurácia média nos dados de treino de cada fold |
| Validação (média) | Acurácia média nos folds de validação (métrica oficial) |
| Validação (dp) | Desvio-padrão da acurácia entre os 25 folds |
| Gap treino-val | Diferença entre treino e validação; valores altos indicam sobreajuste |
| Tempo de treino por fold (s) | Tempo médio de ajuste em cada fold |

As acurácias de cada fold também são guardadas em `scores_por_fold`, para o boxplot comparativo. A função `tabela_resultados()` reúne todas as técnicas avaliadas em uma tabela, que serve de base para a Tabela 2 do relatório.

### 8.4 Treino final e submissão

```python
def treinar_e_submeter(nome_arquivo, estimador):
    estimador.fit(X, y)
    sub = pd.DataFrame({'id': test_ids, 'type': estimador.predict(X_test)})
    sub.to_csv(f'submissions/{nome_arquivo}.csv', index=False)
```

* Depois da avaliação, cada técnica é treinada com **todos** os 371 exemplos de treino. Quando o estimador é um `GridSearchCV`, a busca de hiperparâmetros é refeita com todos os dados, e os melhores hiperparâmetros são exibidos.
* As previsões do teste são salvas na pasta `submissions/`, no formato exigido pelo Kaggle (`id,type`, com os rótulos em texto).
* A função também mostra a distribuição das classes previstas, para conferir se as previsões são plausíveis.

---

## 9. Baseline

```python
baseline = Pipeline([
    ('prep', make_preprocessor()),
    ('model', DummyClassifier(strategy='most_frequent')),
])
avaliar('Baseline: classe majoritária', baseline)
treinar_e_submeter('00_baseline_majoritaria', baseline)
```

* **Técnica:** `DummyClassifier(strategy='most_frequent')`, que ignora os atributos e sempre prevê a classe mais frequente do treino (Ghoul).
* **Objetivo:** servir de referência mínima. Toda técnica deve superar o baseline com folga; uma técnica com desempenho próximo dele indicaria erro na definição do alvo ou nos dados.
* **Avaliação:** feita pelo mesmo protocolo da Seção 8, para ser comparável às demais técnicas.

### 9.1 Resultados

| Medida | Valor |
| ------ | ----- |
| Validação (média $\pm$ dp) | *(preencher com a saída de `avaliar`)* |
| Kaggle — pontuação pública | 0,32325 |
| Kaggle — pontuação privada | 0,32325 |
| Data da submissão | 28/11/2026 |

* A pontuação no Kaggle equivale à proporção de Ghouls no conjunto de teste ($0,32325 \times 529 = 171$ exemplos). Isso confirma que o arquivo de submissão está no formato correto e que o alvo foi definido corretamente.
* A validação do baseline deve ficar perto de $0,35$, a proporção de Ghouls no treino ($34,77\%$). A diferença para o Kaggle vem de a classe Ghoul ser um pouco menos frequente no teste ($32,3\%$), uma pequena diferença de distribuição entre treino e teste.