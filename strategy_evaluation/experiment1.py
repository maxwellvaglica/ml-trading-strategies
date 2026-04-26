import pandas as pd
import matplotlib.pyplot as plt
from ManualStrategy import ManualStrategy
from StrategyLearner import StrategyLearner
from marketsimcode import compute_portvals
import datetime as dt
import random
import numpy as np

def manual_vs_benchmark():
    symbol = 'JPM'
    sv = 100000
    sd = dt.datetime(2008, 1, 1)
    ed = dt.datetime(2009, 12, 31)
    ms = ManualStrategy()
    in_sample_trades = ms.testPolicy(symbol, sd=sd, ed=ed, sv=sv)
    in_sample_benchmark_trades = ms._get_benchmark(symbol, sv=sv)

    in_sample_results = compute_portvals(in_sample_trades, symbol, sv, commission=9.95, impact=0.005)
    benchmark_results = compute_portvals(in_sample_benchmark_trades, symbol, sv, commission=9.95, impact=0.005)

    in_sample_normalized = in_sample_results / in_sample_results.iloc[0]
    benchmark_normalized = benchmark_results / benchmark_results.iloc[0]
    plt.clf()
    in_sample_normalized.plot(color='red')
    benchmark_normalized.plot(color='purple')
    plt.title(f'{symbol} Manual Strategy vs Benchmark\n2008-01-01 - 2009-12-31')
    plt.xlabel('Date')
    plt.ylabel('Normalized Value')
    long_dates = in_sample_trades[in_sample_trades['Shares'] > 0].index
    short_dates = in_sample_trades[in_sample_trades['Shares'] < 0].index
    plt.vlines(long_dates, ymin=min(in_sample_normalized.min(), benchmark_normalized.min()), ymax=max(in_sample_normalized.max(), benchmark_normalized.max()), color='blue', linestyle='dashed')
    plt.vlines(short_dates, ymin=min(in_sample_normalized.min(), benchmark_normalized.min()), ymax=max(in_sample_normalized.max(), benchmark_normalized.max()), color='black', linestyle='dashed')
    plt.legend(['Manual Strategy', 'Benchmark', 'Long Entry', 'Short Entry'])
    plt.savefig(f'images/{symbol}_manual_strategy_2008-01-01.png')

    in_sample_cumulative_return = in_sample_normalized[-1] - 1
    in_sample_daily_returns = in_sample_normalized.copy()
    in_sample_daily_returns[1:] = (in_sample_normalized[1:] / in_sample_normalized[:-1].values) - 1
    in_sample_daily_returns = in_sample_daily_returns[1:]
    in_sample_avg_daily_return = in_sample_daily_returns.mean()
    in_sample_std_daily_return = in_sample_daily_returns.std()

    in_sample_benchmark_cumulative_return = benchmark_normalized[-1] - 1
    in_sample_benchmark_daily_returns = benchmark_normalized.copy()
    in_sample_benchmark_daily_returns[1:] = (benchmark_normalized[1:] / benchmark_normalized[:-1].values) - 1
    in_sample_benchmark_daily_returns = in_sample_benchmark_daily_returns[1:]
    in_sample_benchmark_avg_daily_return = in_sample_benchmark_daily_returns.mean()
    in_sample_benchmark_std_daily_return = in_sample_benchmark_daily_returns.std()

    in_sample_table = pd.DataFrame({
        'Manual Strategy': [in_sample_cumulative_return, in_sample_avg_daily_return, in_sample_std_daily_return],
        'Benchmark': [in_sample_benchmark_cumulative_return, in_sample_benchmark_avg_daily_return, in_sample_benchmark_std_daily_return]
    }, index=['Cumulative Return', 'Average Daily Return', 'STD Daily Return'])
    with open('p8_results.txt', 'w') as f:
        f.write('\nIn Sample\n')
        f.write(in_sample_table.to_string())

    out_of_sample_trades = ms.testPolicy(symbol, sd=dt.datetime(2010, 1, 1), ed=dt.datetime(2011, 12, 31), sv=sv)
    out_of_sample_benchmark_trades = ms._get_benchmark(symbol, sv=sv)

    out_of_sample_results = compute_portvals(out_of_sample_trades, symbol, sv, commission=9.95, impact=0.005)
    out_of_sample_benchmark_results = compute_portvals(out_of_sample_benchmark_trades, symbol, sv, commission=9.95, impact=0.005)

    out_of_sample_normalized = out_of_sample_results / out_of_sample_results.iloc[0]
    out_of_sample_benchmark_normalized = out_of_sample_benchmark_results / out_of_sample_benchmark_results.iloc[0]
    plt.clf()
    out_of_sample_normalized.plot(color='red')
    out_of_sample_benchmark_normalized.plot(color='purple')
    plt.title(f'{symbol} Manual Strategy vs Benchmark\n2010-01-01 - 2011-12-31')
    plt.xlabel('Date')
    plt.ylabel('Normalized Value')
    long_dates = out_of_sample_trades[out_of_sample_trades['Shares'] > 0].index
    short_dates = out_of_sample_trades[out_of_sample_trades['Shares'] < 0].index
    plt.vlines(long_dates, ymin=min(out_of_sample_normalized.min(), out_of_sample_benchmark_normalized.min()), ymax=max(out_of_sample_normalized.max(), out_of_sample_benchmark_normalized.max()), color='blue', linestyle='dashed')
    plt.vlines(short_dates, ymin=min(out_of_sample_normalized.min(), out_of_sample_benchmark_normalized.min()), ymax=max(out_of_sample_normalized.max(), out_of_sample_benchmark_normalized.max()), color='black', linestyle='dashed')
    plt.legend(['Manual Strategy', 'Benchmark', 'Long Entry', 'Short Entry'])
    plt.savefig(f'images/{symbol}_manual_strategy_2011-12-31.png')

    out_of_sample_cumulative_return = out_of_sample_normalized[-1] - 1
    out_of_sample_daily_returns = out_of_sample_normalized.copy()
    out_of_sample_daily_returns[1:] = (out_of_sample_normalized[1:] / out_of_sample_normalized[:-1].values) - 1
    out_of_sample_daily_returns = out_of_sample_daily_returns[1:]
    out_of_sample_avg_daily_return = out_of_sample_daily_returns.mean()
    out_of_sample_std_daily_return = out_of_sample_daily_returns.std()

    out_of_sample_benchmark_cumulative_return = out_of_sample_benchmark_normalized[-1] - 1
    out_of_sample_benchmark_daily_returns = out_of_sample_benchmark_normalized.copy()
    out_of_sample_benchmark_daily_returns[1:] = (out_of_sample_benchmark_normalized[1:] / out_of_sample_benchmark_normalized[:-1].values) - 1
    out_of_sample_benchmark_daily_returns = out_of_sample_benchmark_daily_returns[1:]
    out_of_sample_benchmark_avg_daily_return = out_of_sample_benchmark_daily_returns.mean()
    out_of_sample_benchmark_std_daily_return = out_of_sample_benchmark_daily_returns.std()

    out_of_sample_table = pd.DataFrame({
        'Manual Strategy': [out_of_sample_cumulative_return, out_of_sample_avg_daily_return, out_of_sample_std_daily_return],
        'Benchmark': [out_of_sample_benchmark_cumulative_return, out_of_sample_benchmark_avg_daily_return, out_of_sample_benchmark_std_daily_return]
    }, index=['Cumulative Return', 'Average Daily Return', 'STD Daily Return'])
    with open('p8_results.txt', 'a') as f:
        f.write('\n\nOut of Sample:')
        f.write(f'\n{out_of_sample_table.to_string()}\n')

    return in_sample_normalized, benchmark_normalized, out_of_sample_normalized, out_of_sample_benchmark_normalized

def strategy_vs_benchmark():
    symbol = 'JPM'
    sv = 100000
    sd = dt.datetime(2008, 1, 1)
    ed = dt.datetime(2009, 12, 31)
    st = StrategyLearner(commission=9.95, impact=0.005)
    st.add_evidence(symbol, sd=sd, ed=ed, sv=sv)
    in_sample_trades = st.testPolicy(symbol, sd=sd, ed=ed, sv=sv)
    in_sample_benchmark_trades = st._get_benchmark(symbol, sd=sd, ed=ed, sv=sv)

    in_sample_results = compute_portvals(in_sample_trades, symbol, sv, commission=9.95, impact=0.005)
    benchmark_results = compute_portvals(in_sample_benchmark_trades, symbol, sv, commission=9.95, impact=0.005)

    in_sample_normalized = in_sample_results / in_sample_results.iloc[0]
    benchmark_normalized = benchmark_results / benchmark_results.iloc[0]
    plt.clf()
    in_sample_normalized.plot(color='red')
    benchmark_normalized.plot(color='purple')
    plt.title(f'{symbol} Strategy Learner vs Benchmark\n2008-01-01 - 2009-12-31')
    plt.xlabel('Date')
    plt.ylabel('Normalized Value')
    long_dates = in_sample_trades[in_sample_trades['Shares'] > 0].index
    short_dates = in_sample_trades[in_sample_trades['Shares'] < 0].index
    plt.vlines(long_dates, ymin=min(in_sample_normalized.min(), benchmark_normalized.min()), ymax=max(in_sample_normalized.max(), benchmark_normalized.max()), color='blue', linestyle='dashed')
    plt.vlines(short_dates, ymin=min(in_sample_normalized.min(), benchmark_normalized.min()), ymax=max(in_sample_normalized.max(), benchmark_normalized.max()), color='black', linestyle='dashed')
    plt.legend(['Strategy Learner', 'Benchmark', 'Long Entry', 'Short Entry'])
    plt.savefig(f'images/{symbol}_strategy_learner_2008-01-01.png')

    in_sample_cumulative_return = in_sample_normalized[-1] - 1
    in_sample_daily_returns = in_sample_normalized.copy()
    in_sample_daily_returns[1:] = (in_sample_normalized[1:] / in_sample_normalized[:-1].values) - 1
    in_sample_daily_returns = in_sample_daily_returns[1:]
    in_sample_avg_daily_return = in_sample_daily_returns.mean()
    in_sample_std_daily_return = in_sample_daily_returns.std()

    in_sample_benchmark_cumulative_return = benchmark_normalized[-1] - 1
    in_sample_benchmark_daily_returns = benchmark_normalized.copy()
    in_sample_benchmark_daily_returns[1:] = (benchmark_normalized[1:] / benchmark_normalized[:-1].values) - 1
    in_sample_benchmark_daily_returns = in_sample_benchmark_daily_returns[1:]
    in_sample_benchmark_avg_daily_return = in_sample_benchmark_daily_returns.mean()
    in_sample_benchmark_std_daily_return = in_sample_benchmark_daily_returns.std()

    in_sample_table = pd.DataFrame({
        'Strategy Learner': [in_sample_cumulative_return, in_sample_avg_daily_return, in_sample_std_daily_return],
        'Benchmark': [in_sample_benchmark_cumulative_return, in_sample_benchmark_avg_daily_return, in_sample_benchmark_std_daily_return]
    }, index=['Cumulative Return', 'Average Daily Return', 'STD Daily Return'])
    with open('p8_results.txt', 'a') as f:
        f.write('\nIn Sample\n')
        f.write(in_sample_table.to_string())

    out_of_sample_trades = st.testPolicy(symbol, sd=dt.datetime(2010, 1, 1), ed=dt.datetime(2011, 12, 31), sv=sv)
    out_of_sample_benchmark_trades = st._get_benchmark(symbol, sd=dt.datetime(2010, 1 ,1), ed=dt.datetime(2011, 12, 31), sv=sv)

    out_of_sample_results = compute_portvals(out_of_sample_trades, symbol, sv, commission=9.95, impact=0.005)
    out_of_sample_benchmark_results = compute_portvals(out_of_sample_benchmark_trades, symbol, sv, commission=9.95, impact=0.005)

    out_of_sample_normalized = out_of_sample_results / out_of_sample_results.iloc[0]
    out_of_sample_benchmark_normalized = out_of_sample_benchmark_results / out_of_sample_benchmark_results.iloc[0]
    plt.clf()
    out_of_sample_normalized.plot(color='red')
    out_of_sample_benchmark_normalized.plot(color='purple')
    plt.title(f'{symbol} Strategy Learner vs Benchmark\n2010-01-01 - 2011-12-31')
    plt.xlabel('Date')
    plt.ylabel('Normalized Value')
    long_dates = out_of_sample_trades[out_of_sample_trades['Shares'] > 0].index
    short_dates = out_of_sample_trades[out_of_sample_trades['Shares'] < 0].index
    plt.vlines(long_dates, ymin=min(out_of_sample_normalized.min(), out_of_sample_benchmark_normalized.min()), ymax=max(out_of_sample_normalized.max(), out_of_sample_benchmark_normalized.max()), color='blue', linestyle='dashed')
    plt.vlines(short_dates, ymin=min(out_of_sample_normalized.min(), out_of_sample_benchmark_normalized.min()), ymax=max(out_of_sample_normalized.max(), out_of_sample_benchmark_normalized.max()), color='black', linestyle='dashed')
    plt.legend(['Strategy Learner', 'Benchmark', 'Long Entry', 'Short Entry'])
    plt.savefig(f'images/{symbol}_strategy_learner_2011-12-31.png')

    out_of_sample_cumulative_return = out_of_sample_normalized[-1] - 1
    out_of_sample_daily_returns = out_of_sample_normalized.copy()
    out_of_sample_daily_returns[1:] = (out_of_sample_normalized[1:] / out_of_sample_normalized[:-1].values) - 1
    out_of_sample_daily_returns = out_of_sample_daily_returns[1:]
    out_of_sample_avg_daily_return = out_of_sample_daily_returns.mean()
    out_of_sample_std_daily_return = out_of_sample_daily_returns.std()

    out_of_sample_benchmark_cumulative_return = out_of_sample_benchmark_normalized[-1] - 1
    out_of_sample_benchmark_daily_returns = out_of_sample_benchmark_normalized.copy()
    out_of_sample_benchmark_daily_returns[1:] = (out_of_sample_benchmark_normalized[1:] / out_of_sample_benchmark_normalized[:-1].values) - 1
    out_of_sample_benchmark_daily_returns = out_of_sample_benchmark_daily_returns[1:]
    out_of_sample_benchmark_avg_daily_return = out_of_sample_benchmark_daily_returns.mean()
    out_of_sample_benchmark_std_daily_return = out_of_sample_benchmark_daily_returns.std()

    out_of_sample_table = pd.DataFrame({
        'Strategy Learner': [out_of_sample_cumulative_return, out_of_sample_avg_daily_return, out_of_sample_std_daily_return],
        'Benchmark': [out_of_sample_benchmark_cumulative_return, out_of_sample_benchmark_avg_daily_return, out_of_sample_benchmark_std_daily_return]
    }, index=['Cumulative Return', 'Average Daily Return', 'STD Daily Return'])
    with open('p8_results.txt', 'a') as f:
        f.write('\n\nOut of Sample:')
        f.write(f'\n{out_of_sample_table.to_string()}\n')

    return in_sample_normalized, benchmark_normalized, out_of_sample_normalized, out_of_sample_benchmark_normalized

def manual_vs_strategy_vs_benchmark(manual_comparison_vals, strategy_comparison_vals):
    manual_in_sample = manual_comparison_vals[0]
    manual_benchmark_in_sample = manual_comparison_vals[1]
    manual_out_of_sample = manual_comparison_vals[2]
    manual_benchmark_out_of_sample = manual_comparison_vals[3]

    strategy_in_sample = strategy_comparison_vals[0]
    strategy_benchmark_in_sample = strategy_comparison_vals[1]
    strategy_out_of_sample = strategy_comparison_vals[2]
    strategy_benchmark_out_of_sample = strategy_comparison_vals[3]

    plt.clf()
    manual_in_sample.plot(color='red')
    strategy_in_sample.plot(color='blue')
    manual_benchmark_in_sample.plot(color='purple')

    plt.title('Manual Strategy vs Strategy Learner vs Benchmark\nIn Sample')
    plt.xlabel('Date')
    plt.ylabel('Normalized Value')
    plt.legend(['Manual Strategy', 'Strategy Learner', 'Benchmark'])
    plt.savefig('images/manual_vs_strategy_vs_benchmark_in_sample.png')

    plt.clf()
    manual_out_of_sample.plot(color='red')
    strategy_out_of_sample.plot(color='blue')
    manual_benchmark_out_of_sample.plot(color='purple')

    plt.title('Manual Strategy vs Strategy Learner vs Benchmark\nOut of Sample')
    plt.xlabel('Date')
    plt.ylabel('Normalized Value')
    plt.legend(['Manual Strategy', 'Strategy Learner', 'Benchmark'])
    plt.savefig('images/manual_vs_strategy_vs_benchmark_out_of_sample.png')

def run_experiment1():
    manual_comparison_vals = manual_vs_benchmark()
    strategy_comparison_vals = strategy_vs_benchmark()
    manual_vs_strategy_vs_benchmark(manual_comparison_vals, strategy_comparison_vals)
