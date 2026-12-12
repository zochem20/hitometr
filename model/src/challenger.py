"""Alternative classifiers on the numeric demand design."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.rank_model import RankModel


class Challenger:
    def __init__(self, kind, regularization):
        self.kind = kind
        self.regularization = regularization

    def fit(self, x, y):
        self.design = RankModel("quadratic", 5)
        features = self.design._matrix(x, fit=True)[:,1:]
        if self.kind == "rbf":
            self.model = SVC(C=self.regularization, gamma=.003, probability=False)
        elif self.kind == "hist":
            self.model = HistGradientBoostingClassifier(max_iter=300, max_leaf_nodes=7,
                learning_rate=.035, min_samples_leaf=65, l2_regularization=self.regularization)
        else:
            self.model = MLPClassifier(hidden_layer_sizes=(24, 12), alpha=self.regularization,
                max_iter=160, random_state=47, early_stopping=True, n_iter_no_change=14)
        self.model.fit(features, y)
        if self.kind == "rbf":
            self.link = StandardScaler().fit(self.model.decision_function(features).reshape(-1,1))
        return self

    def score(self, x):
        features = self.design._matrix(x)[:,1:]
        if self.kind == "rbf":
            return self.model.decision_function(features)
        return self.model.predict_proba(features)[:,1]
