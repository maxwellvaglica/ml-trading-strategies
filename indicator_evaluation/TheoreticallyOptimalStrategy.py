import datetime as dt
import numpy as np
import pandas as pd
from util import get_data, plot_data
import matplotlib.pyplot as plt
from marketsimcode import compute_portvals

class TheoreticallyOptimalStrategy():
    def __init__(self):
        pass

    def _get_benchmark(self, symbol, sv):
        benchmark = self.stocks.copy(deep=True)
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
        benchmark_cumulative_return = (cash_available / sv) - 1
        benchmark_std_daily_return = benchmark['daily_return'].std()
        benchmark_mean_daily_return = benchmark['daily_return'].mean()

        trades_df = pd.DataFrame({'Shares': [1000, 1000], 'Order': ['BUY', 'SELL'], 'Symbol': [symbol, symbol]}, index=[benchmark.index[0], benchmark.index[-1]])

        stats = pd.DataFrame(data=[benchmark_cumulative_return, benchmark_std_daily_return, benchmark_mean_daily_return], index=['cumulative_return', 'std_daily_return', 'mean_daily_return'], columns=['Value'])
        with open('p6_results.txt', 'w') as f:
            f.write('Benchmark Strategy\n')
            f.write(f"cumulative_return: {benchmark_cumulative_return}\n")
            f.write(f"std_daily_return: {benchmark_std_daily_return}\n")
            f.write(f"mean_daily_return: {benchmark_mean_daily_return}\n")

        return trades_df

    def _get_optimization(self, symbol, sv=100000):
        stocks = self.stocks.copy(deep=True)
        stocks['Shares'] = 0
        stocks['BUY'] = 0
        stocks['SELL'] = 0
        stocks['Value'] = 0
        stocks['daily_return'] = 0

        cash_available = sv

        for i in range(1, len(stocks)):
            stocks['Value'].iloc[i] = stocks['Shares'].iloc[i] * stocks[[symbol]].iloc[i]
        stocks['Cash'] = cash_available

        for i in range(1, len(stocks)):
            if i < len(stocks) - 1 and stocks.loc[stocks.index[i+1], symbol] > stocks.loc[stocks.index[i], symbol]:
                if stocks.loc[stocks.index[i], 'Shares'] == 0:
                    stocks.loc[stocks.index[i:], 'Shares'] += 1000
                    stocks.loc[stocks.index[i], 'BUY'] = 1000
                    cash_available -= 1000 * stocks[symbol][i]
                elif stocks.loc[stocks.index[i], 'Shares'] == -1000:
                    stocks.loc[stocks.index[i:], 'Shares'] += 2000
                    stocks.loc[stocks.index[i], 'BUY'] = 2000
                    cash_available -= 2000 * stocks[symbol][i]
                elif stocks.loc[stocks.index[i], 'Shares'] == 1000:
                    stocks.loc[stocks.index[i:], 'Shares'] += 0
                    stocks.loc[stocks.index[i], 'BUY'] = 0
                    cash_available -= 0
            if i < len(stocks) - 1 and stocks.loc[stocks.index[i+1], symbol] < stocks.loc[stocks.index[i], symbol]:
                if stocks.loc[stocks.index[i], 'Shares'] == 0:
                    stocks.loc[stocks.index[i:], 'Shares'] -= 1000
                    stocks.loc[stocks.index[i], 'SELL'] = 1000
                    cash_available += 1000 * stocks[symbol][i]
                elif stocks.loc[stocks.index[i], 'Shares'] == -1000:
                    stocks.loc[stocks.index[i:], 'Shares'] += 0
                    stocks.loc[stocks.index[i], 'SELL'] = 0
                    cash_available += 0
                elif stocks.loc[stocks.index[i], 'Shares'] == 1000:
                    stocks.loc[stocks.index[i:], 'Shares'] -= 2000
                    stocks.loc[stocks.index[i], 'SELL'] = 2000
                    cash_available += 2000 * stocks[symbol][i]

            stocks.loc[stocks.index[i], 'Value'] = stocks.loc[stocks.index[i], 'Shares'] * stocks.loc[stocks.index[i], symbol]
            stocks.loc[stocks.index[i:], 'Cash'] = cash_available

        stocks['Total_Value'] = stocks['Value'] + stocks['Cash']
        stocks['daily_return'] = (stocks['Total_Value'] / stocks['Total_Value'].shift(1)) - 1

        cumulative_return = (stocks['Total_Value'].iloc[-1] / stocks['Total_Value'].iloc[0]) - 1
        std_daily_return = stocks['daily_return'].std()
        mean_daily_return = stocks['daily_return'].mean()

        stats = pd.DataFrame(data=[cumulative_return, std_daily_return, mean_daily_return], index=['cumulative_return', 'std_daily_return', 'mean_daily_return'], columns=['Value'])
        with open('p6_results.txt', 'a') as f:
            f.write('Theoretically Optimal Strategy\n')
            f.write(f"cumulative_return: {cumulative_return}\n")
            f.write(f"std_daily_return: {std_daily_return}\n")
            f.write(f"mean_daily_return: {mean_daily_return}\n")

        stocks['SELL'] = stocks['SELL'].apply(lambda x: -1 * abs(x))

        stocks['Trade'] = 0
        for i in range(len(stocks)):
            if stocks['BUY'].iloc[i] != 0:
                stocks['Trade'].iloc[i] += stocks['BUY'].iloc[i]
            if stocks['SELL'].iloc[i] != 0:
                stocks['Trade'].iloc[i] += stocks['SELL'].iloc[i]

        trades = stocks.copy(deep=True)[['Trade']]
        trades.columns = ['Shares']
        trades = trades[trades['Shares'] != 0]
        return trades

    def testPolicy(self, symbol='JPM', sd=dt.datetime(2008, 1, 1), ed=dt.datetime(2009,12,31), sv = 100000):
        self.stocks = get_data([symbol], pd.date_range(sd, ed))[[symbol]]
        self.stocks.fillna(method='ffill', inplace=True)
        self.stocks.fillna(method='bfill', inplace=True)

        benchmark_trades_df = self._get_benchmark(symbol, sv)
        benchmark_trade_stats = compute_portvals(benchmark_trades_df, symbol, sv)
        optimized_trades_df = self._get_optimization(symbol, sv)
        optimized_trade_stats = compute_portvals(optimized_trades_df, symbol, sv)
        benchmark_normalized = benchmark_trade_stats / benchmark_trade_stats.iloc[0]
        optimized_normalized = optimized_trade_stats / optimized_trade_stats.iloc[0]
        benchmark_normalized.plot(color='purple')
        optimized_normalized.plot(color='red')
        plt.title('Benchmark vs TOS')
        plt.legend(['Benchmark', 'TOS'])
        plt.xlabel('Date')
        plt.ylabel('Normalized Value')
        plt.savefig('images/TOSvBenchmark.png')
        return optimized_trades_df


if __name__ == "__main__":
    tos = TheoreticallyOptimalStrategy()
    tos.testPolicy()
