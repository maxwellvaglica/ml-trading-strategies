import datetime as dt
import random
import pandas as pd
import util as ut
import numpy as np
from indicators import Indicators
from BagLearner import BagLearner
from RTLearner import RTLearner
from marketsimcode import compute_portvals
import scipy.stats as stats

class StrategyLearner(object):
    def __init__(self, verbose=False, impact=0.0, commission=0.0):
        self.verbose = verbose
        self.impact = impact
        self.commission = commission
        self.ind = Indicators()

    def add_evidence(self, symbol, sd, ed, sv=10000):
        date_range = pd.date_range(sd, ed)
        stock_data = ut.get_data([symbol],date_range)
        stock_data = stock_data[[symbol]]
        stock_data.fillna(method='ffill', inplace=True)
        stock_data.fillna(method='bfill', inplace=True)
        normalized_stock_data = stock_data / stock_data.iloc[0]

        momentum = self.ind.calculate_momentum(normalized_stock_data)
        momentum = momentum.apply(lambda x: 0 if str(x) == 'nan' else x)
        ema = self.ind.calculate_ema(normalized_stock_data)
        ema = ema.apply(lambda x: 0 if str(x) == 'nan' else x)
        ppo = self.ind.calculate_ppo(stock_data)
        ppo = ppo.apply(lambda x: 0 if str(x) == 'nan' else x)

        daily_returns = (stock_data[symbol] / stock_data[symbol].shift(-1)) - 1
        daily_returns = daily_returns.apply(lambda x: 0 if str(x) == 'nan' else x)
        daily_returns = daily_returns.apply(lambda x: 1 if x > (0) else -1 if x < (0) else 0)
        data_x = np.column_stack((momentum, ppo, ema))
        data_y = daily_returns.values
        best = -999999
        best_learner = None
        bags = 10
        leaf_size = 5
        for i in range(0, 10):
            self.learner = BagLearner(learner=RTLearner, kwargs={"leaf_size": leaf_size}, bags=bags, boost=False, verbose=False)
            self.learner.add_evidence(data_x, data_y)
            trades = self.testPolicy(symbol=symbol, sd=sd, ed=ed, sv=sv)
            portvals = compute_portvals(trades, symbol, sv, self.commission, self.impact)
            profit = portvals.iloc[-1] - portvals.iloc[0]
            bags += 10
            leaf_size += 2
            if profit > best:
                best = profit
                best_learner = self.learner
        self.learner = best_learner


    def testPolicy(self, symbol="JPM", sd=dt.datetime(2009, 1, 1), ed=dt.datetime(2010, 1, 1), sv=10000):
        date_range = pd.date_range(sd, ed)
        stock_data = ut.get_data([symbol], date_range)
        stock_data = stock_data[[symbol]]
        stock_data.fillna(method='ffill', inplace=True)
        stock_data.fillna(method='bfill', inplace=True)
        normalized_stock_data = stock_data / stock_data.iloc[0]
        momentum = self.ind.calculate_momentum(normalized_stock_data)
        ema = self.ind.calculate_ema(normalized_stock_data)
        ppo = self.ind.calculate_ppo(stock_data)
        query_points = np.column_stack((momentum, ema, ppo))
        query_results = self.learner.query(query_points)
        stock_data['Shares'] = 0
        stock_data['BUY'] = 0
        stock_data['SELL'] = 0
        stock_data['Value'] = 0
        stock_data['daily_return'] = 0

        cash_available = sv
        for i in range(1, len(stock_data)):
            stock_data['Value'].iloc[i] = stock_data['Shares'].iloc[i] * stock_data[[symbol]].iloc[i]
        stock_data['Cash'] = cash_available

        for i in range(len(stock_data)):
            if i < len(stock_data) - 1 and query_results[i] == -1:
                if stock_data['Shares'].iloc[i] == 0:
                    stock_data.loc[stock_data.index[i:], 'Shares'] += 1000
                    stock_data.loc[stock_data.index[i], 'BUY'] = 1000
                    cash_available -= 1000 * stock_data[symbol].iloc[i]
                elif stock_data['Shares'].iloc[i] == -1000:
                    stock_data.loc[stock_data.index[i:], 'Shares'] += 2000
                    stock_data.loc[stock_data.index[i], 'BUY'] = 2000
                    cash_available -= 2000 * stock_data[symbol].iloc[i]
                elif stock_data['Shares'].iloc[i] == 1000:
                    stock_data.loc[stock_data.index[i:], 'Shares'] += 0
                    stock_data.loc[stock_data.index[i], 'BUY'] = 0
                    cash_available -= 0
            elif i < len(stock_data) - 1 and query_results[i] == 1:
                if stock_data['Shares'].iloc[i] == 0:
                    stock_data.loc[stock_data.index[i:], 'Shares'] -= 1000
                    stock_data.loc[stock_data.index[i], 'SELL'] = 1000
                    cash_available += 1000 * stock_data[symbol].iloc[i]
                elif stock_data['Shares'].iloc[i] == -1000:
                    stock_data.loc[stock_data.index[i:], 'Shares'] += 0
                    stock_data.loc[stock_data.index[i], 'SELL'] = 0
                    cash_available += 0
                elif stock_data['Shares'].iloc[i] == 1000:
                    stock_data.loc[stock_data.index[i:], 'Shares'] -= 2000
                    stock_data.loc[stock_data.index[i], 'SELL'] = 2000
                    cash_available += 2000 * stock_data[symbol].iloc[i]
            else:
                stock_data.loc[stock_data.index[i:], 'Shares'] += 0
                stock_data.loc[stock_data.index[i], 'BUY'] = 0
                cash_available -= 0

            stock_data.loc[stock_data.index[i], 'Value'] = stock_data.loc[stock_data.index[i], 'Shares'] * stock_data.loc[stock_data.index[i], symbol]
            stock_data.loc[stock_data.index[i:], 'Cash'] = cash_available

        stock_data['Total_Value'] = stock_data['Value'] + stock_data['Cash']
        stock_data['daily_return'] = (stock_data['Total_Value'] / stock_data['Total_Value'].shift(1)) - 1

        stock_data['SELL'] = stock_data['SELL'] * -1
        stock_data['Trade'] = 0
        for i in range(len(stock_data)):
            if stock_data['BUY'].iloc[i] != 0:
                stock_data['Trade'].iloc[i] += stock_data['BUY'].iloc[i]
            if stock_data['SELL'].iloc[i] != 0:
                stock_data['Trade'].iloc[i] += stock_data['SELL'].iloc[i]

        trades = stock_data.copy(deep=True)[['Trade']]
        trades.columns = ['Shares']
        return trades

    def _get_benchmark(self, symbol, sd, ed, sv):
        benchmark = ut.get_data([symbol], pd.date_range(sd, ed))[[symbol]]
        benchmark.fillna(method='ffill', inplace=True)
        benchmark.fillna(method='bfill', inplace=True)
        benchmark['Shares'] = 1000
        benchmark['Value'] = 0
        benchmark['Value'].iloc[0] = benchmark['Shares'].iloc[0] * benchmark[[symbol]].iloc[0]
        benchmark['daily_return'] = 0
        cash_available = sv - benchmark['Value'].iloc[0]

        for i in range(1, len(benchmark)):
            benchmark['Value'].iloc[i] = benchmark['Shares'].iloc[i] * benchmark[[symbol]].iloc[i]
            if i > 0:
                benchmark['daily_return'].iloc[i] = (benchmark['Value'].iloc[i] / benchmark['Value'].iloc[i - 1]) - 1

        cash_available += benchmark['Value'].iloc[-1]
        trades_df = pd.DataFrame({'Shares': [1000, 1000], 'Order': ['BUY', 'SELL'], 'Symbol': [symbol, symbol]}, index=[benchmark.index[0], benchmark.index[-1]])
        return trades_df

if __name__ == "__main__":
    symbol = 'JPM'
    # symbol = 'SINE_FAST_NOISE'
    st = StrategyLearner(commission=9.95, impact=0.005)
    st.add_evidence(symbol, dt.datetime(2008, 1, 1), dt.datetime(2009, 12, 31), 100000)
    st.testPolicy(symbol, dt.datetime(2008, 1, 1), dt.datetime(2009, 12, 31), 100000)
