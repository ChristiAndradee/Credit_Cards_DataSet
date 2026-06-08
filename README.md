# classifiers-ml

Projeto de estudo de classificadores de machine learning usando scikit-learn. Cada base de dados é classificada por um ou mais modelos, com tratamento de dados ausentes, balanceamento de classes e busca de hiperparâmetros.

> Repositório de estudo, licenciado sob MIT.

## Estrutura do projeto

```
classifiers-ml/
├── bank/                  # classificador da base Bank Marketing (em construção)
├── cartao/                # classificador de inadimplência de cartão de crédito
├── datasets/              # bases de dados (.csv, .txt)
├── estudos/               # material de aula e enunciados
├── models/                # modelos treinados (.pkl)
├── pima/                  # classificador da base Pima Diabetes
├── plots/                 # matrizes de confusão e gráficos gerados
├── LICENSE
├── README.md
└── requirements.txt
```

## Configuração do ambiente

O projeto usa Python 3.12. Recomenda-se trabalhar dentro de um ambiente virtual.

### 1. Clonar o repositório

```bash
git clone <url-do-repositorio>
cd classifiers-ml
```

### 2. Criar e ativar o ambiente virtual

```bash
python -m venv .venv
source .venv/bin/activate     # Linux / macOS
# .venv\Scripts\activate      # Windows
```

### 3. Instalar as dependências

```bash
pip install -r requirements.txt
```

As dependências principais são: scikit-learn, pandas, matplotlib e imbalanced-learn (imblearn).

## Classificador Pima Diabetes

Classifica a base Pima Indians Diabetes (768 instâncias, 8 atributos + alvo `Outcome`) usando três modelos: Random Forest, Support Vector Machine e K-Nearest Neighbors.

### Pipeline

O fluxo está organizado em quatro arquivos:

- **`dados.py`** — classe `PreparadorDados`, que concentra leitura do CSV, tratamento de ausentes (zeros inválidos viram NaN e são imputados por média em Glucose, BloodPressure, SkinThickness e BMI, ou mediana em Insulin, conforme a assimetria de cada distribuição) e a divisão treino/teste (hold-out, `test_size=0.3`) com SMOTE aplicado **somente no treino**, após o split, para evitar vazamento. Inclui também a função `persistir_modelo`, usada para gravar modelos e escaladores em `models/`.
- **`treinamento.py`** — classe `Treinador`, que reúne o treino dos três modelos (`ajustar_floresta`, `ajustar_svm`, `ajustar_knn`) via `RandomizedSearchCV` e a avaliação (`avaliar_modelo`: acurácia, sensibilidade, especificidade e matriz de confusão salva em `plots/`). SVM e KNN normalizam os dados com `StandardScaler`, pois são sensíveis à escala das features.
- **`inferencia.py`** — classe `Inferidor`, que carrega os modelos persistidos e gera predições para novos registros; quando o modelo exige normalização (SVM e KNN), o escalador correspondente é aplicado antes da predição. Executável diretamente para testar um paciente fictício.
- **`main.py`** — orquestra o pipeline: prepara os dados, treina os três classificadores e compara o desempenho.

### Como rodar

A partir da pasta `pima/`:

```bash
cd pima
python main.py
```

A execução imprime no terminal as métricas de cada modelo, salva os modelos treinados em `models/` e as matrizes de confusão em `plots/`.

## Classificador Cartão de Crédito (Banco AgoraVai)

Determina se um cliente de cartão de crédito ficará inadimplente no mês seguinte e qual o seu risco (score), a partir da base `default_of_credit_card_clients` (30.000 clientes, 23 atributos + alvo `default payment next month`). Usa quatro modelos: Random Forest, Gradient Boosting, Support Vector Machine e K-Nearest Neighbors.

### Decisões sobre os dados

Análise da base (sem valores ausentes; classes desbalanceadas em ~78% adimplentes x 22% inadimplentes) levou às seguintes remoções de colunas:

- **`ID`** — identificador único (30.000 valores distintos), sem valor preditivo.
- **`BILL_AMT2` a `BILL_AMT6`** — fortemente colineares com `BILL_AMT1` (correlação 0,80–0,95) e com a menor informação mútua de toda a base. Um teste de ablação confirmou que removê-las praticamente não altera o desempenho (ROC-AUC 0,7665 → 0,7643), eliminando redundância que prejudica modelos sensíveis à escala (SVM, KNN). Mantém-se apenas `BILL_AMT1` (fatura mais recente).

As demais colunas são mantidas. As categóricas (`SEX`, `EDUCATION`, `MARRIAGE`) são codificadas em variáveis indicadoras (one-hot). `SEX` poderia ainda ser removida por questão ética/legal em score de crédito — basta acrescentá-la a `COLUNAS_REMOVER` em `cartao/dados.py`.

### Pipeline (`cartao/`)

- **`dados.py`** — classe `PreparadorDados`: leitura do CSV (`sep=';'`), remoção de colunas, codificação one-hot, split estratificado (`test_size=0.3`) e SMOTE somente no treino. Salva a ordem das colunas (`colunas_features`) para alinhar a inferência, além da função `persistir_modelo`.
- **`treinamento.py`** — classe `Treinador`: treina os quatro modelos (`ajustar_floresta`, `ajustar_gradient_boosting`, `ajustar_svm`, `ajustar_knn`) com `RandomizedSearchCV` otimizando ROC-AUC, e avalia (`avaliar_modelo`: acurácia, ROC-AUC, sensibilidade, especificidade + matriz de confusão). A busca usa `cv=3` (a base é grande). No SVM a busca roda sem probabilidade e o melhor modelo é reajustado com `probability=True` para habilitar o `predict_proba`.
- **`inferencia.py`** — classe `Inferidor`: carrega os modelos e, para cada cliente novo, devolve a classe prevista e a **distribuição de probabilidade** (`predict_proba`), incluindo o score de risco = probabilidade de inadimplência.
- **`main.py`** — orquestra o pipeline, treina os quatro modelos, compara o desempenho e **seleciona o melhor modelo pela ROC-AUC**.

### Como rodar

A partir da pasta `cartao/`:

```bash
cd cartao
python main.py        # treina, avalia e seleciona o melhor modelo
python inferencia.py  # prevê o risco de clientes novos com a distribuição de probabilidade
```

> Observação de desempenho: o SVM com kernel é o gargalo nesta base (~30 mil linhas). A configuração padrão é enxuta (`cv=3`, buscas pequenas), mas o treino completo ainda pode levar alguns minutos em máquinas com poucos núcleos. Os parâmetros de busca (`cv`, `n_iter`) são ajustáveis em `Treinador`.

## Licença

Distribuído sob a licença MIT. Veja o arquivo `LICENSE` para mais detalhes.
