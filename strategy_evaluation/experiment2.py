import pandas as pd
import matplotlib.pyplot as plt
from ManualStrategy import ManualStrategy
from StrategyLearner import StrategyLearner
from marketsimcode import compute_portvals
import datetime as dt
import random
import numpy as np

def strategy_vs_benchmark():
    symbol = 'JPM'
    sv = 100000
    sd = dt.datetime(2008, 1, 1)
    ed = dt.datetime(2009, 12, 31)

    st = StrategyLearner(commission=0, impact=0.005)
    st.add_evidence(symbol, sd=sd, ed=ed, sv=sv)
    in_sample_trades_005 = st.testPolicy(symbol, sd=sd, ed=ed, sv=sv)
    in_sample_results_005 = compute_portvals(in_sample_trades_005, symbol, sv, commission=0, impact=0.005)
    in_sample_normalized_005 = in_sample_results_005 / in_sample_results_005.iloc[0]
    plt.clf()
    plt.title("Strategy Learner\nEffect of Impact")
    plt.plot(in_sample_normalized_005, label="Strategy Learner")

    st = StrategyLearner(commission=0, impact=0.001)
    st.add_evidence(symbol, sd=sd, ed=ed, sv=sv)
    in_sample_trades_001 = st.testPolicy(symbol, sd=sd, ed=ed, sv=sv)
    in_sample_results_001 = compute_portvals(in_sample_trades_001, symbol, sv, commission=0, impact=0.001)
    in_sample_normalized_001 = in_sample_results_001 / in_sample_results_001.iloc[0]
    plt.plot(in_sample_normalized_001, label="Strategy Learner")

    st = StrategyLearner(commission=0, impact=0.0001)
    st.add_evidence(symbol, sd=sd, ed=ed, sv=sv)
    in_sample_trades_0001 = st.testPolicy(symbol, sd=sd, ed=ed, sv=sv)
    in_sample_results_0001 = compute_portvals(in_sample_trades_0001, symbol, sv, commission=0, impact=0.0001)
    in_sample_normalized_0001 = in_sample_results_0001 / in_sample_results_0001.iloc[0]
    plt.plot(in_sample_normalized_0001, label="Strategy Learner")

    plt.legend(["Impact 0.005", "Impact 0.001",  "Impact 0.0001"])
    plt.xlabel("Date")
    plt.ylabel("Normalized Portfolio Value")
    plt.savefig("images/impact.png")

    #plot number of trades for each impact
    num_trades_001 = len(in_sample_trades_001[in_sample_trades_001['Shares']!= 0])
    num_trades_005 = len(in_sample_trades_005[in_sample_trades_005['Shares']!= 0])
    num_trades_0001 = len(in_sample_trades_0001[in_sample_trades_0001['Shares']!= 0])
    plt.clf()
    plt.title("Strategy Learner\nNumber of Trades")
    plt.bar(["Impact 0.005", "Impact 0.001", "Impact 0.0001"], [num_trades_001, num_trades_005, num_trades_0001])
    plt.xlabel("Impact")
    plt.ylabel("Number of Trades")
    plt.savefig("images/impact_trades.png")


def run_experiment2():
    strategy_vs_benchmark()
