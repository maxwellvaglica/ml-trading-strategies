

import datetime as dt
import random
import pandas as pd
import util as ut
import matplotlib.pyplot as plt

#previous scripts
from indicators import Indicators
from marketsimcode import compute_portvals


class ManualStrategy():
    '''
    I think that i still need to fix so that it uses the rolling period window end as the trading date
    and not the current date its looking at. Then the entry points will be different from the BUY/SELL signal dates.
    '''
    def __init__(self):
        pass

    def in_sample_setup(self, symbol):
        in_sample = ut.get_data([symbol], pd.date_range(self.start_date, self.end_date))[[symbol]]
        in_sample.fillna(method='ffill', inplace=True)
        in_sample.fillna(method='bfill', inplace=True)
        normalized_in_sample = in_sample / in_sample.iloc[0]
        ind = Indicators()
        ind.symbol = symbol
        momentum = ind.calculate_momentum(normalized_in_sample)
        ema = ind.calculate_ema(normalized_in_sample)
        ppo = ind.calculate_ppo(in_sample)

        in_sample['Momentum'] = momentum
        in_sample['EMA'] = ema
        in_sample['PPO'] = ppo

        in_sample['Shares'] = 0
        in_sample['BUY'] = 0
        in_sample['SELL'] = 0
        in_sample['Value'] = 0
        in_sample['daily_return'] = 0
        return in_sample

    def calculate_in_sample_trades(self, symbol, in_sample, sv):
        cash_available = sv

        for i in range(1, len(in_sample)):
            in_sample['Value'].iloc[i] = in_sample['Shares'].iloc[i] * in_sample[[symbol]].iloc[i]
        in_sample['Cash'] = cash_available

        for i in range(1, len(in_sample)):
            momentum = in_sample['Momentum'].iloc[i]
            ema = in_sample['EMA'].iloc[i]
            ppo = in_sample['PPO'].iloc[i]
            if (momentum and ppo and ema):
                if momentum < -0.1 and (ppo > 0.75 or ema > 0.5):
                    weight = 1
                elif momentum >= -0.05 and (ppo < -0.75 or ema < 0):
                    weight = -1
                else:
                    weight = 0
            else:
                weight = 0

            if (i < len(in_sample) - 1) and weight > 0:
                if in_sample.loc[in_sample.index[i], 'Shares'] == 0:
                    in_sample.loc[in_sample.index[i:], 'Shares'] += 1000
                    in_sample.loc[in_sample.index[i], 'BUY'] = 1000
                    cash_available -= 1000 * in_sample[symbol][i]
                elif in_sample.loc[in_sample.index[i], 'Shares'] == -1000:
                    in_sample.loc[in_sample.index[i:], 'Shares'] += 2000
                    in_sample.loc[in_sample.index[i], 'BUY'] = 2000
                    cash_available -= 2000 * in_sample[symbol][i]
                elif in_sample.loc[in_sample.index[i], 'Shares'] == 1000:
                    in_sample.loc[in_sample.index[i:], 'Shares'] += 0
                    in_sample.loc[in_sample.index[i], 'BUY'] = 0
                    cash_available -= 0
            elif (i < len(in_sample) - 1) and weight < 0:
                if in_sample.loc[in_sample.index[i], 'Shares'] == 0:
                    in_sample.loc[in_sample.index[i:], 'Shares'] -= 1000
                    in_sample.loc[in_sample.index[i], 'SELL'] = 1000
                    cash_available += 1000 * in_sample[symbol][i]
                elif in_sample.loc[in_sample.index[i], 'Shares'] == -1000:
                    in_sample.loc[in_sample.index[i:], 'Shares'] += 0
                    in_sample.loc[in_sample.index[i], 'SELL'] = 0
                    cash_available += 0
                elif in_sample.loc[in_sample.index[i], 'Shares'] == 1000:
                    in_sample.loc[in_sample.index[i:], 'Shares'] -= 2000
                    in_sample.loc[in_sample.index[i], 'SELL'] = 2000
                    cash_available += 2000 * in_sample[symbol][i]
            else:
                in_sample.loc[in_sample.index[i:], 'Shares'] += 0
                in_sample.loc[in_sample.index[i], 'BUY'] = 0
                in_sample.loc[in_sample.index[i], 'SELL'] = 0
                in_sample.loc[in_sample.index[i:], 'Cash'] += 0

            in_sample.loc[in_sample.index[i], 'Value'] = in_sample.loc[in_sample.index[i], 'Shares'] * in_sample.loc[
                in_sample.index[i], symbol]
            in_sample.loc[in_sample.index[i:], 'Cash'] = cash_available

        in_sample['Total_Value'] = in_sample['Value'] + in_sample['Cash']
        in_sample['daily_return'] = (in_sample['Total_Value'] / in_sample['Total_Value'].shift(1)) - 1

        cumulative_return = (in_sample['Total_Value'].iloc[-1] / in_sample['Total_Value'].iloc[0]) - 1
        std_daily_return = in_sample['daily_return'].std()
        mean_daily_return = in_sample['daily_return'].mean()

        in_sample['SELL'] = in_sample['SELL'].apply(lambda x: -1 * abs(x))

        in_sample['Trade'] = 0
        for i in range(len(in_sample)):
            if in_sample['BUY'].iloc[i] != 0:
                in_sample['Trade'].iloc[i] += in_sample['BUY'].iloc[i]
            if in_sample['SELL'].iloc[i] != 0:
                in_sample['Trade'].iloc[i] += in_sample['SELL'].iloc[i]

        trades = in_sample.copy(deep=True)[['Trade']]
        trades.columns = ['Shares']
        trades = trades[trades['Shares'] != 0]

        trades = trades.append(pd.DataFrame({'Shares': [trades['Shares'].iloc[-1] * -1]}, index=[in_sample.index[-1]]))
        return trades

    def _get_benchmark(self, symbol, sv):
        benchmark = ut.get_data([symbol], pd.date_range(self.start_date, self.end_date))[[symbol]]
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
        benchmark_cumulative_return = (cash_available / sv) - 1
        benchmark_std_daily_return = benchmark['daily_return'].std()
        benchmark_mean_daily_return = benchmark['daily_return'].mean()

        trades_df = pd.DataFrame({'Shares': [1000, 1000], 'Order': ['BUY', 'SELL'], 'Symbol': [symbol, symbol]}, index=[benchmark.index[0], benchmark.index[-1]])
        return trades_df

    def testPolicy(self, symbol='JPM', sd=dt.datetime(2008, 1, 1), ed=dt.datetime(2009, 12, 31), sv=100000):
        self.symbol = symbol
        self.start_date = sd
        self.end_date = ed
        in_sample = self.in_sample_setup(symbol)
        in_sample_trades = self.calculate_in_sample_trades(symbol, in_sample, sv)
        return in_sample_trades

if __name__ == "__main__":
    ms = ManualStrategy()
    ms.testPolicy('JPM', sd=dt.datetime(2008, 1, 1), ed=dt.datetime(2009,12,31), sv=100000)
    ms.testPolicy('JPM', sd=dt.datetime(2010, 1, 1), ed=dt.datetime(2011,12,31), sv=100000)
