
import math

import numpy as np

# this function should return a dataset (X and Y) that will work
# better for linear regression than decision trees
def best_4_lin_reg(seed=1489683273):
    """
    Returns data that performs significantly better with LinRegLearner than DTLearner.
    The data set should include from 2 to 10 columns in X, and one column in Y.
    The data should contain from 10 (minimum) to 1000 (maximum) rows.

    :param seed: The random seed for your data generation.
    :type seed: int
    :return: Returns data that performs significantly better with LinRegLearner than DTLearner.
    :rtype: numpy.ndarray
    """
    np.random.seed(seed)
    x = np.random.random((500, 10))
    y = (np.sum(x, axis=1)**2) / x.shape[1]
    return x, y


def best_4_dt(seed=1489683273):
    """
    Returns data that performs significantly better with DTLearner than LinRegLearner.
    The data set should include from 2 to 10 columns in X, and one column in Y.
    The data should contain from 10 (minimum) to 1000 (maximum) rows.

    :param seed: The random seed for your data generation.
    :type seed: int
    :return: Returns data that performs significantly better with DTLearner than LinRegLearner.
    :rtype: numpy.ndarray
    """
    np.random.seed(seed)
    x = np.random.random((1000, 3))
    y = np.ones(1000)
    feature_weights = np.random.random((3, 1))
    feature_1_median = np.median(x[:, 0])
    feature_2_median = np.median(x[:, 1])
    feature_3_median = np.median(x[:, 2])
    y[x[:, 0] > feature_1_median] *= feature_weights[0, 0]
    y[x[:, 1] > feature_2_median] *= feature_weights[1, 0]
    y[x[:, 2] > feature_3_median] *= feature_weights[2, 0]
    return x, y

if __name__ == "__main__":
    pass
