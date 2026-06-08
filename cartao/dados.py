import os
import pandas as pd
from collections import Counter
from pickle import dump
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

PASTA_CARTAO = os.path.dirname(os.path.abspath(__file__))
RAIZ_PROJETO = os.path.dirname(PASTA_CARTAO)
PASTA_DATASETS = os.path.join(RAIZ_PROJETO, 'datasets')
PASTA_MODELOS = os.path.join(RAIZ_PROJETO, 'models')
PASTA_PLOTS = os.path.join(RAIZ_PROJETO, 'plots')


class PreparadorDados:

    COLUNAS_REMOVER = ['ID', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']
    COLUNAS_CATEGORICAS = ['SEX', 'EDUCATION', 'MARRIAGE']
    COLUNA_ALVO = 'default payment next month'

    def __init__(self, caminho_base=None, proporcao_teste=0.3, semente=42):
        self.caminho_base = caminho_base or os.path.join(PASTA_DATASETS, 'default_of_credit_card_clients.csv')
        self.proporcao_teste = proporcao_teste
        self.semente = semente

    def ler_base(self):
        return pd.read_csv(self.caminho_base, sep=';')

    def tratar_e_codificar(self, base):
        base_tratada = base.drop(columns=[c for c in self.COLUNAS_REMOVER if c in base.columns])

        base_tratada = pd.get_dummies(
            base_tratada, columns=self.COLUNAS_CATEGORICAS, drop_first=True, dtype=int
        )
        return base_tratada

    def dividir_e_balancear(self, base_codificada):
        X = base_codificada.drop(columns=[self.COLUNA_ALVO])
        y = base_codificada[self.COLUNA_ALVO]

        persistir_modelo(list(X.columns), 'colunas_features')

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.proporcao_teste, random_state=self.semente, stratify=y
        )

        print(f'Distribuição das classes pré-SMOTE  -> {Counter(y_train)}')

        balanceador = SMOTE(random_state=self.semente)
        X_train, y_train = balanceador.fit_resample(X_train, y_train)

        print(f'Distribuição das classes pós-SMOTE  -> {Counter(y_train)}\n')

        return X_train, X_test, y_train, y_test

    def executar(self):
        base = self.ler_base()
        base_codificada = self.tratar_e_codificar(base)
        X_train, X_test, y_train, y_test = self.dividir_e_balancear(base_codificada)

        print('Conjuntos prontos após o balanceamento:')
        print(f'  treino  X={X_train.shape}  y={y_train.shape}')
        print(f'  teste   X={X_test.shape}  y={y_test.shape}\n')

        return X_train, X_test, y_train, y_test


def persistir_modelo(objeto, nome_arquivo):
    os.makedirs(PASTA_MODELOS, exist_ok=True)
    caminho = os.path.join(PASTA_MODELOS, f'Cartao_{nome_arquivo}.pkl')
    dump(objeto, open(caminho, 'wb'))
