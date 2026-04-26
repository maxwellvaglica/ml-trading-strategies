import pandas as pd
import matplotlib.pyplot as plt
from ManualStrategy import ManualStrategy
from StrategyLearner import StrategyLearner
from marketsimcode import compute_portvals
import datetime as dt
import random
import numpy as np
from experiment1 import run_experiment1
from experiment2 import run_experiment2

if __name__ == "__main__":
    random.seed(2)
    np.random.seed(2)
    run_experiment1()
    run_experiment2()
