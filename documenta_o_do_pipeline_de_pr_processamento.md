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

---

## 6. Divisão Final para Modelagem

```python
X_train = combined.iloc[:len(df_train)]
X_test = combined.iloc[len(df_train):]
```

* Após a codificação da coluna `color`, o DataFrame `combined` é fatiado de volta ao seu estado original utilizando o tamanho de `df_train` como ponto de corte.
* O script finaliza imprimindo os novos formatos de `X_train` e `X_test` e exibindo uma prévia dos dados prontos para alimentar o algoritmo `RandomForestClassifier`.