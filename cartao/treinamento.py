import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (accuracy_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay)

from dados import persistir_modelo, PASTA_PLOTS


class Treinador:
    """Centraliza o treino dos quatro classificadores (Random Forest,
    Gradient Boosting, SVM e KNN) e a avaliação de qualquer um deles.
    SVM e KNN recebem normalização porque são sensíveis à escala.

    cv e os n_iter são parâmetros: a base tem 30 mil linhas, então 10 folds
    (como na Pima) seria caro. O padrão usa cv=3 e buscas enxutas."""

    def __init__(self, cv=3, semente=42, verbose=1, n_jobs=-1):
        self.cv = cv
        self.semente = semente
        self.verbose = verbose
        self.n_jobs = n_jobs

    def _normalizar(self, X_train, X_test):
        # ajusta o escalador no treino e aplica a mesma transformação no teste
        escalador = StandardScaler()
        X_train_norm = escalador.fit_transform(X_train)
        X_test_norm = escalador.transform(X_test)
        return escalador, X_train_norm, X_test_norm

    def _buscar_melhor(self, estimador, grade, X, y, n_iter):
        # busca de hiperparâmetros compartilhada; otimiza pela ROC-AUC, métrica
        # central em score de crédito e adequada a classes desbalanceadas
        busca = RandomizedSearchCV(
            estimator=estimador,
            param_distributions=grade,
            n_iter=n_iter,
            cv=self.cv,
            scoring='roc_auc',
            verbose=self.verbose,
            n_jobs=self.n_jobs,
            random_state=self.semente,
        )
        busca.fit(X, y)
        return busca.best_estimator_, busca.best_params_

    def ajustar_floresta(self, X_train, y_train, n_iter=10):
        grade = {
            'n_estimators': [int(x) for x in np.linspace(50, 300, 10)],
            'max_depth': [None] + [int(x) for x in np.linspace(5, 40, 8)],
            'criterion': ['gini', 'entropy'],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2'],
        }
        estimador = RandomForestClassifier(random_state=self.semente, n_jobs=self.n_jobs)
        melhor, _ = self._buscar_melhor(estimador, grade, X_train, y_train, n_iter)

        # não precisa de escala; salva apenas o modelo
        persistir_modelo(melhor, 'classificador_rf')
        return melhor

    def ajustar_gradient_boosting(self, X_train, y_train, n_iter=8):
        grade = {
            'n_estimators': [100, 150, 200, 300],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'max_depth': [2, 3, 4, 5],
            'subsample': [0.8, 1.0],
            'min_samples_leaf': [1, 5, 10],
        }
        estimador = GradientBoostingClassifier(random_state=self.semente)
        melhor, _ = self._buscar_melhor(estimador, grade, X_train, y_train, n_iter)

        # como a floresta, não precisa de escala
        persistir_modelo(melhor, 'classificador_gb')
        return melhor

    def ajustar_svm(self, X_train, y_train, X_test, n_iter=5):
        grade = {
            'C': [0.1, 1, 10],                  # regularização
            'kernel': ['rbf', 'linear'],        # formato da fronteira de decisão
            'gamma': ['scale', 0.01, 0.1],      # alcance de cada ponto (só rbf)
        }
        escalador, X_train_norm, X_test_norm = self._normalizar(X_train, X_test)

        # a busca roda com probability=False (bem mais rápido nesta base grande)
        estimador = SVC(random_state=self.semente, probability=False)
        _, params = self._buscar_melhor(estimador, grade, X_train_norm, y_train, n_iter)

        # o melhor conjunto é reajustado com probability=True, necessário para
        # o predict_proba (distribuição de probabilidade) na inferência
        melhor = SVC(random_state=self.semente, probability=True, **params)
        melhor.fit(X_train_norm, y_train)

        persistir_modelo(melhor, 'classificador_svm')
        persistir_modelo(escalador, 'escalador_svm')
        return melhor, X_test_norm

    def ajustar_knn(self, X_train, y_train, X_test, n_iter=10):
        grade = {
            'n_neighbors': [5, 7, 9, 11, 15, 21],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan'],
        }
        escalador, X_train_norm, X_test_norm = self._normalizar(X_train, X_test)
        estimador = KNeighborsClassifier()
        melhor, _ = self._buscar_melhor(estimador, grade, X_train_norm, y_train, n_iter)

        persistir_modelo(melhor, 'classificador_knn')
        persistir_modelo(escalador, 'escalador_knn')
        return melhor, X_test_norm

    def avaliar_modelo(self, modelo, X_test, y_test, nome_modelo='modelo'):
        y_pred = modelo.predict(X_test)
        # probabilidade da classe positiva (inadimplente) para a ROC-AUC
        y_prob = modelo.predict_proba(X_test)[:, 1]

        acuracia = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        sensibilidade = tp / (tp + fn)
        especificidade = tn / (tn + fp)

        print(f'\n[ Resultados :: {nome_modelo} ]')
        print(f'  Acurácia ......... {acuracia:.4f}')
        print(f'  ROC-AUC .......... {auc:.4f}')
        print(f'  Sensibilidade .... {sensibilidade:.4f}')
        print(f'  Especificidade ... {especificidade:.4f}')

        # matriz de confusão salva como imagem (pasta criada se necessário)
        os.makedirs(PASTA_PLOTS, exist_ok=True)
        ConfusionMatrixDisplay.from_estimator(modelo, X_test, y_test)
        plt.title(f'Matriz de Confusão :: {nome_modelo}')
        plt.savefig(os.path.join(PASTA_PLOTS, f'Cartao_{nome_modelo}_confusion_matrix.png'))
        plt.close()

        return {
            'modelo': nome_modelo,
            'acuracia': acuracia,
            'auc': auc,
            'sensibilidade': sensibilidade,
            'especificidade': especificidade,
        }
