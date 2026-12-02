# Ghouls, Goblins, and Ghosts... Boo! — Trabalho Final de Machine Learning

Trabalho final da disciplina de Machine Learning (Ciência da Computação, UPF), por **Rafael Krüger Ferreira** e **Frederico Linck Poerschke**.

O objetivo é classificar criaturas em três classes (*Ghoul*, *Goblin* e *Ghost*) no desafio do Kaggle [Ghouls, Goblins, and Ghosts... Boo!](https://www.kaggle.com/competitions/ghouls-goblins-and-ghosts-boo), comparando três técnicas sob um protocolo único de validação cruzada aninhada.

| Técnica | Validação (média ± dp) | Kaggle (público) |
| --- | --- | --- |
| Baseline (classe majoritária) | 0,3477 ± 0,0053 | 0,32325 |
| Regressão logística | 0,7558 ± 0,0443 | **0,73724** |
| SVM (kernel RBF) | 0,7423 ± 0,0442 | 0,73345 |
| Random Forest | 0,7240 ± 0,0585 | 0,69943 |

## Arquivos

| Arquivo | Conteúdo |
| --- | --- |
| `TrabalhoFinalMachineLearning.ipynb` | Notebook com todas as etapas: download dos dados, análise exploratória, protocolo de avaliação, as três tentativas, submissões e comparação |
| `documenta_o_do_pipeline_de_pr_processamento.md` | Documentação do carregamento, da análise exploratória, do pré-processamento e do protocolo |
| `requirements.txt` | Dependências Python |
| `submissions/` | Criada pelo notebook ao executar; recebe os CSVs enviados ao Kaggle |

## Dados

Os dados do desafio **não estão no repositório**. Eles são obtidos do Kaggle:

- Página da competição: <https://www.kaggle.com/competitions/ghouls-goblins-and-ghosts-boo/data>
- Arquivos usados: `train.csv` (371 exemplos, com a classe) e `test.csv` (529 exemplos, sem a classe).

Antes de baixar, é preciso ter uma conta no Kaggle e **aceitar as regras da competição** na página do desafio (aba *Rules*). Sem isso, o download pela API é recusado.

## Como executar

### No Google Colab (recomendado)

1. Na sua conta do Kaggle, gere um token da API em *Settings → API → Create New Token*.
2. No Colab, abra o painel de segredos (ícone de chave na barra lateral) e crie um segredo chamado `KAGGLE_API_TOKEN` com o valor do token. Libere o acesso do notebook a ele.
3. Abra `TrabalhoFinalMachineLearning.ipynb` no Colab e execute todas as células em ordem (*Runtime → Run all*).

O notebook baixa os dados automaticamente com o `kagglehub`. Todas as bibliotecas já vêm instaladas no Colab, exceto em versões antigas do ambiente; se faltar alguma, rode `!pip install -r requirements.txt` numa célula.

### Localmente

1. Use Python 3.10 ou superior e instale as dependências:

   ```bash
   pip install -r requirements.txt
   pip install jupyter
   ```

2. A primeira célula do notebook lê o token pelos segredos do Colab (`google.colab.userdata`), que não existem fora dele. Localmente, troque essa célula por:

   ```python
   import os
   os.environ["KAGGLE_API_TOKEN"] = "<seu token>"
   import kagglehub
   import pandas as pd
   import numpy as np
   import matplotlib.pyplot as plt
   import seaborn as sns
   ```

   Outra opção é baixar `train.csv` e `test.csv` manualmente da página da competição e, na célula de carregamento, apontar a variável `path` para a pasta onde eles estão (ajustando os nomes de `train.csv.zip`/`test.csv.zip` para `train.csv`/`test.csv`, se baixar descompactados).

3. Abra o notebook com `jupyter notebook` e execute todas as células em ordem.

## Ordem de execução

As seções do notebook dependem das anteriores e devem ser executadas na ordem:

1. **Importe dos arquivos** — autentica na API do Kaggle e baixa os dados.
2. **Importação e EDA** — carrega `train.csv` e `test.csv` e gera os gráficos e tabelas da análise exploratória.
3. **Protocolo único de avaliação** — define `SEED = 42`, a validação externa (5 partições × 5 repetições), a validação interna (5 partições), o pré-processador e as funções `avaliar`, `tabela_resultados` e `treinar_e_submeter`.
4. **Baseline** — avalia e gera a submissão do `DummyClassifier`.
5. **Funções auxiliares** — opções de pré-processamento testadas nas buscas e a função `diagnostico`.
6. **Tentativas 1 a 3** — regressão logística, Random Forest e SVM: busca de hiperparâmetros, avaliação, matriz de confusão e geração da submissão de cada uma.
7. **Comparação entre as técnicas** — tabela de resultados, boxplot por partição e comparações pareadas.

A execução completa leva alguns minutos; a validação aninhada da Random Forest é a etapa mais demorada. Como todas as partições e buscas usam a semente fixa, a reexecução reproduz as mesmas acurácias; só os tempos de treinamento variam com a máquina.

## Submissão ao Kaggle

Ao final, a pasta `submissions/` contém:

- `00_baseline_majoritaria.csv`
- `01_regressao_logistica.csv`
- `02_random_forest.csv`
- `03_svm_rbf.csv`

Cada arquivo segue o formato exigido (`id,type`) e pode ser enviado em *Late Submission* na página do desafio. As pontuações do Kaggle na última célula do notebook foram anotadas manualmente após as submissões.
