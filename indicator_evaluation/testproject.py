import datetime as dt
import numpy as np
import pandas as pd
from util import get_data, plot_data
import matplotlib.pyplot as plt
from TheoreticallyOptimalStrategy import TheoreticallyOptimalStrategy
from indicators import Indicators
from marketsimcode import compute_portvals

def run_report():
    ind = Indicators()
    stock_data = ind.load_stock_data('JPM', dt.datetime(2008, 1, 1), dt.datetime(2009, 12, 31))
    normalized_data = stock_data / stock_data.iloc[0]
    ind.plot_bollinger(normalized_data)
    ind.plot_momentum(normalized_data)
    ind.plot_ema(normalized_data)
    ind.plot_ppo(stock_data)
    ind.plot_cci(stock_data)
    ind.plot_stock_data(normalized_data)

    tos = TheoreticallyOptimalStrategy()
    tos.testPolicy()

if __name__ == "__main__":
    run_report()
