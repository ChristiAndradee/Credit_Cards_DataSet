from dados import PreparadorDados, persistir_modelo
from treinamento import Treinador

if __name__ == "__main__":
    print('==================================================')
    print('  Inadimplência de cartão - Banco AgoraVai')
    print('==================================================\n')

    # 1) fluxo de dados: carrega, remove colunas, codifica, divide e balanceia
    preparador = PreparadorDados()
    X_train, X_test, y_train, y_test = preparador.executar()

    # 2) treino dos quatro classificadores
    treinador = Treinador()

    print('>> Treino em andamento :: Random Forest')
    rf = treinador.ajustar_floresta(X_train, y_train)

    print('\n>> Treino em andamento :: Gradient Boosting')
    gb = treinador.ajustar_gradient_boosting(X_train, y_train)

    print('\n>> Treino em andamento :: Support Vector Machine')
    svm, X_test_svm = treinador.ajustar_svm(X_train, y_train, X_test)

    print('\n>> Treino em andamento :: K-Nearest Neighbors')
    knn, X_test_knn = treinador.ajustar_knn(X_train, y_train, X_test)

    # 3) avaliação (SVM e KNN usam o teste já normalizado pelo respectivo escalador)
    print('\n>> Comparando o desempenho dos modelos')
    resultados = [
        treinador.avaliar_modelo(rf, X_test, y_test, 'Random Forest'),
        treinador.avaliar_modelo(gb, X_test, y_test, 'Gradient Boosting'),
        treinador.avaliar_modelo(svm, X_test_svm, y_test, 'Support Vector Machine'),
        treinador.avaliar_modelo(knn, X_test_knn, y_test, 'K-Nearest Neighbors'),
    ]

    # 4) seleção do melhor modelo pela ROC-AUC
    melhor = max(resultados, key=lambda r: r['auc'])
    persistir_modelo(melhor['modelo'], 'melhor_modelo')

    print('\n==================================================')
    print(f"  Melhor modelo: {melhor['modelo']}  (ROC-AUC = {melhor['auc']:.4f})")
    print('==================================================')
