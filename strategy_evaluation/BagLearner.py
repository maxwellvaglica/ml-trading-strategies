import numpy as np
import math
from scipy import stats

class BagLearner(object):
    def __init__(self, learner=None, kwargs={}, bags=0, boost=False, verbose=False):
        self.learner = learner
        self.kwargs = kwargs
        self.learners = {}
        self.bags = bags
        self.boost = boost
        self.verbose = verbose

    def add_evidence(self, data_x, data_y):
        combined_data = np.column_stack((data_x, data_y))
        combined_data = combined_data[~np.isnan(combined_data).any(axis=1)]
        np.random.shuffle(combined_data)
        if self.bags > len(combined_data):
            self.bags = len(combined_data)
        for i in range(0, self.bags):
            self.learners[f'learner{i}'] = {'obj': self.learner(**self.kwargs),
                                            'number': i}
        combined_data = np.array_split(combined_data, self.bags)
        x_data_random = [data[:, :-1] for data in combined_data]
        y_data_random = [data[:, -1] for data in combined_data]
        for i in range(len(self.learners)):
            self.learners[f'learner{i}']['obj'].add_evidence(x_data_random[i], y_data_random[i])

    def query(self, points):
        results = []
        for learner in self.learners:
            query_result = self.learners[learner]['obj'].query(points)
            results.append(query_result)
        results = np.array(results)
        return stats.mode(results, axis=0)[0][0]

if __name__ == "__main__":
    pass
