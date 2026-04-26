import numpy as np
import math
from scipy import stats


class RTLearner(object):
    def __init__(self, leaf_size=0, verbose=False):
        self.ls = leaf_size
        self.v = verbose

    def build_tree(self, data):
        if data.shape[0] == 0:
            return np.array([[-1, np.nan, np.nan, np.nan]])
        if data.shape[0] <= self.ls or data.shape[0] == 1 or np.unique(data[:, 0]).shape[0] == 1:
            return np.array([[-1, data[0, 0], np.nan, np.nan]])
        else:
            random_feature = np.random.randint(1, data.shape[1])
            split_val = stats.mode(data[:, random_feature])[0][0]
            left = data[data[:, random_feature] <= split_val]
            right = data[data[:, random_feature] > split_val]
            if left.shape[0] == 0:
                leftree = self.build_tree(np.array([[-1, stats.mode(data[:, random_feature])[0][0], np.nan, np.nan]]))
            else:
                leftree = self.build_tree(left)
            if right.shape[0] == 0:
                rightree = self.build_tree(np.array([[-1, stats.mode(data[:, random_feature])[0][0], np.nan, np.nan]]))
            else:
                rightree = self.build_tree(right)
            root = np.array([random_feature, split_val, 1, leftree.shape[0] + 1])
            return np.vstack((root, leftree, rightree))

    def add_evidence(self, data_x, data_y):
        self.decision_tree = self.build_tree(np.column_stack((data_y, data_x)))

    def query(self, points):
        result = np.array([])
        for point in points:
            i = 0
            while self.decision_tree[i, 0] != -1:
                feature_index = int(self.decision_tree[i, 0])
                split_val = self.decision_tree[i, 1]
                left_index = int(self.decision_tree[i, 2])
                right_index = int(self.decision_tree[i, 3])
                if point[feature_index-1] <= split_val:
                    i += left_index
                else:
                    i += right_index
                if i >= self.decision_tree.shape[0]:
                    i = self.decision_tree.shape[0] - 1
            result = np.append(result, self.decision_tree[i, 1])
        return np.array(result)

if __name__ == "__main__":
    pass
