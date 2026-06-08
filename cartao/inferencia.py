import os
import pandas as pd
from pickle import load

PASTA_MODELOS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')

COLUNAS_REMOVER = ['ID', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']
COLUNAS_CATEGORICAS = ['SEX', 'EDUCATION', 'MARRIAGE']


class Inferidor:

    def __init__(self, pasta_modelos=None):
        self.pasta_modelos = pasta_modelos or PASTA_MODELOS
        self.colunas_features = self._carregar_pkl('colunas_features')

    def _carregar_pkl(self, nome_arquivo):
        caminho = os.path.join(self.pasta_modelos, f'Cartao_{nome_arquivo}.pkl')
        return load(open(caminho, 'rb'))

    def _preparar(self, df_novos):
        dados = df_novos.drop(columns=[c for c in COLUNAS_REMOVER if c in df_novos.columns])
        dados = pd.get_dummies(
            dados, columns=[c for c in COLUNAS_CATEGORICAS if c in dados.columns],
            drop_first=True, dtype=int
        )
        return dados.reindex(columns=self.colunas_features, fill_value=0)

    def prever(self, df_novos, nome_modelo, nome_escalador=None):
        modelo = self._carregar_pkl(nome_modelo)
        dados = self._preparar(df_novos)

        if nome_escalador is not None:
            escalador = self._carregar_pkl(nome_escalador)
            dados = escalador.transform(dados)

        classes = modelo.predict(dados)
        probabilidades = modelo.predict_proba(dados)
        return classes, probabilidades

    def relatar(self, df_novos, nome_modelo, nome_escalador=None, rotulo='modelo'):
        classes, probs = self.prever(df_novos, nome_modelo, nome_escalador)
        print(f'\n--- {rotulo} ---')
        for i, classe in enumerate(classes):
            p_adimplente, p_inadimplente = probs[i][0], probs[i][1]
            situacao = 'INADIMPLENTE' if classe == 1 else 'adimplente'
            print(f'  Cliente {i + 1}: previsão = {situacao}')
            print(f'    distribuição -> adimplente {p_adimplente:.2%} | inadimplente {p_inadimplente:.2%}')
            print(f'    score de risco (prob. de inadimplência) = {p_inadimplente:.4f}')


if __name__ == "__main__":

    clientes_novos = pd.DataFrame([
        {
        #atrasos constantes e nada pago -> risco alto
            'LIMIT_BAL': 50000, 'SEX': 'M', 'EDUCATION': 'Middle School ',
            'MARRIAGE': 'Married', 'AGE': 29,
            'PAY_0': 2, 'PAY_2': 2, 'PAY_3': 2, 'PAY_4': 2, 'PAY_5': 2, 'PAY_6': 2,
            'BILL_AMT1': 48000,
            'PAY_AMT1': 0, 'PAY_AMT2': 0, 'PAY_AMT3': 0,
            'PAY_AMT4': 0, 'PAY_AMT5': 0, 'PAY_AMT6': 0,
        },
        {
            #sempre em dia e pagando bem -> risco baixo
            'LIMIT_BAL': 300000, 'SEX': 'F', 'EDUCATION': 'High School ',
            'MARRIAGE': 'Widowed', 'AGE': 45,
            'PAY_0': -1, 'PAY_2': -1, 'PAY_3': -1, 'PAY_4': -1, 'PAY_5': -1, 'PAY_6': -1,
            'BILL_AMT1': 12000,
            'PAY_AMT1': 12000, 'PAY_AMT2': 5000, 'PAY_AMT3': 8000,
            'PAY_AMT4': 3000, 'PAY_AMT5': 6000, 'PAY_AMT6': 4000,
        },
        {
            #um atraso recente, depois em dia, pagamentos parciais -> intermediário
            'LIMIT_BAL': 120000, 'SEX': 'F', 'EDUCATION': 'Elementary School ',
            'MARRIAGE': 'Married', 'AGE': 38,
            'PAY_0': 1, 'PAY_2': 0, 'PAY_3': 0, 'PAY_4': 0, 'PAY_5': 0, 'PAY_6': 0,
            'BILL_AMT1': 65000,
            'PAY_AMT1': 3000, 'PAY_AMT2': 2500, 'PAY_AMT3': 3000,
            'PAY_AMT4': 2800, 'PAY_AMT5': 2600, 'PAY_AMT6': 3000,
        },
        {
            #jovem, em dia e quitando grandes parcelas -> risco baixo
            'LIMIT_BAL': 200000, 'SEX': 'M', 'EDUCATION': 'Short-Cycle Tertiary Education',
            'MARRIAGE': 'Never Married', 'AGE': 31,
            'PAY_0': 0, 'PAY_2': 0, 'PAY_3': 0, 'PAY_4': 0, 'PAY_5': 0, 'PAY_6': 0,
            'BILL_AMT1': 40000,
            'PAY_AMT1': 15000, 'PAY_AMT2': 12000, 'PAY_AMT3': 10000,
            'PAY_AMT4': 11000, 'PAY_AMT5': 9000, 'PAY_AMT6': 13000,
        },
        {
            #atrasos crescentes, fatura no limite e quase nada pago -> risco muito alto
            'LIMIT_BAL': 30000, 'SEX': 'F', 'EDUCATION': 'Middle School ',
            'MARRIAGE': 'Divorced', 'AGE': 52,
            'PAY_0': 3, 'PAY_2': 3, 'PAY_3': 2, 'PAY_4': 2, 'PAY_5': 2, 'PAY_6': 2,
            'BILL_AMT1': 29500,
            'PAY_AMT1': 0, 'PAY_AMT2': 500, 'PAY_AMT3': 0,
            'PAY_AMT4': 0, 'PAY_AMT5': 600, 'PAY_AMT6': 0,
        },
    ])

    inferidor = Inferidor()

    # 0 = adimplente | 1 = inadimplente
    print('=== Predição de risco para novos clientes (Banco AgoraVai) ===')
    inferidor.relatar(clientes_novos, 'classificador_rf', rotulo='Random Forest')
    inferidor.relatar(clientes_novos, 'classificador_gb', rotulo='Gradient Boosting')
    inferidor.relatar(clientes_novos, 'classificador_svm', 'escalador_svm', rotulo='Support Vector Machine')
    inferidor.relatar(clientes_novos, 'classificador_knn', 'escalador_knn', rotulo='K-Nearest Neighbors')
