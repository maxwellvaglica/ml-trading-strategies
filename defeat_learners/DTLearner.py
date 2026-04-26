
import numpy as np
import math


class DTLearner(object):
    def __init__(self, leaf_size=0, verbose=False):
        self.ls = leaf_size
        self.v = verbose

    def _best_feature(self, data):
        '''
        hidden method to find the feature with the best correlation to the target column
        uing abs because that what it said in the lecture
        '''
        highest_correlation = 0
        feature_to_use = 0
        for i in range(1, data.shape[1]):
            coeff = np.corrcoef(data[:, 0], data[:, i])[1, 0]
            if abs(coeff) > abs(highest_correlation):
                highest_correlation, feature_to_use = abs(coeff), i
        return feature_to_use

    def build_tree(self, data):
        if data.shape[0] <= self.ls or data.shape[0] == 1 or np.unique(data[:, 0]).shape[0] == 1:
            return np.array([[-1, data[0, 0], np.nan, np.nan]])
        else:
            best_feature = self._best_feature(data)
            split_val = np.median(data[:, best_feature])
            left = data[data[:, best_feature] <= split_val]
            right = data[data[:, best_feature] > split_val]
            if left.shape[0] == 0 or right.shape[0] == 0:
                return np.array([[-1, np.median(data[:, best_feature]), np.nan, np.nan]])
            left_tree = self.build_tree(left)
            right_tree = self.build_tree(right)
            root = np.array([best_feature, split_val, 1, left_tree.shape[0] + 1])
            return np.vstack((root, left_tree, right_tree))

    def add_evidence(self, data_x, data_y):
        self.decision_tree = self.build_tree(np.column_stack((data_y, data_x)))

    def query(self, points):
        result = np.array([])
        for point in points:
            i = 0
            while self.decision_tree[i, 0] != -1:
                feature_index = int(self.decision_tree[i, 0]) - 1
                split_val = self.decision_tree[i, 1]
                left_index = int(self.decision_tree[i, 2])
                right_index = int(self.decision_tree[i, 3])
                if point[feature_index] <= split_val:
                    i += left_index
                else:
                    i += right_index
                if i >= self.decision_tree.shape[0]:
                    i = self.decision_tree.shape[0] - 1
            result = np.append(result, self.decision_tree[i, 1])
        return np.array(result)


if __name__ == "__main__":
    pass
