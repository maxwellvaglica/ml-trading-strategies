import numpy as np
import math
from BagLearner import BagLearner
from LinRegLearner import LinRegLearner

class InsaneLearner(object):
    def __init__(self, verbose=False):
        self.learners = [BagLearner(learner=LinRegLearner, bags=20) for i in range(20)]

    def add_evidence(self, data_x, data_y):
        for learner in self.learners:
            learner.add_evidence(data_x, data_y)

    def query(self, points):
        return lambda x: np.mean([learner.query(points) for learner in self.learners], axis=0)
