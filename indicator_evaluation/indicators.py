import datetime as dt
import numpy as np
import pandas as pd
from util import get_data, plot_data
import matplotlib.pyplot as plt

class Indicators:
    '''
    indicator functions:
        1. caclulate_b_percent
        2. calculate_momentum
        3. calculate_ema
        4. caclulate_ppo
        5. calculate_cci

    plot functions:
        1. plot_bollinger
        2. plot_momentum
        3. plot_ema
        4. plot_ppo
        5. plot_cci
    '''
    def __init__(self):
        pass

    def load_stock_data(self, symbol, start_date, end_date):
        self.symbol = symbol
        dates = pd.date_range(start_date, end_date)
        stocks = get_data([symbol], dates)
        return stocks[symbol]

    def calculate_moving_average(self, stock_data):
        return stock_data.rolling(window=14).mean().values

    def calculate_rolling_standard_deviation(self, stock_data):
        return stock_data.rolling(window=14).std().values

    def set_bollinger_bands(self, stock_data):
        df = pd.DataFrame({self.symbol: stock_data.values,
                                'Moving Average': self.calculate_moving_average(stock_data),
                                'Rolling Standard Deviation': self.calculate_rolling_standard_deviation(stock_data)},
                                index=stock_data.index)
        df['Upper Bollinger Band'] = df['Moving Average'] + (df['Rolling Standard Deviation'] * 2)
        df['Lower Bollinger Band'] = df['Moving Average'] - (df['Rolling Standard Deviation'] * 2)
        return df

    def calculate_b_percent(self, stock_data):
        return (stock_data[self.symbol] - stock_data['Lower Bollinger Band']) / (stock_data['Upper Bollinger Band'] - stock_data['Lower Bollinger Band'])

    def normalize_data(self, df):
        return df[self.symbol] / df[self.symbol].iloc[0]

    def plot_bollinger(self, stock_data):
        stock_data = self.set_bollinger_bands(stock_data)
        stock_data['B%'] = self.calculate_b_percent(stock_data).values
        plt.clf()
        stock_data[[self.symbol, 'Moving Average', 'Upper Bollinger Band', 'Lower Bollinger Band']].plot()
        plt.legend(['JPM', 'Moving Average', 'Upper Bollinger Band', 'Lower Bollinger Band'])
        plt.title('JPM Bollinger Bands with 14-Day Window')
        plt.savefig('images/bollinger.png')

        plt.clf()
        plt.figure(figsize=(10, 5))
        stock_data['B%_upper'] = stock_data['B%'].mean() + (2 * stock_data['B%'].std())
        stock_data['B%_lower'] = stock_data['B%'].mean() - (2 * stock_data['B%'].std())
        stock_data['B%'].plot()
        stock_data['B%_upper'].plot(color='red', linestyle='--')
        stock_data['B%_lower'].plot(color='red', linestyle='--')
        plt.legend(['B%'])
        plt.title('JPM Bollinger %B with 14-Day Window')
        plt.xlabel('Date')
        plt.ylabel('B%')
        plt.savefig('images/b_percent.png')

    def calculate_momentum(self, stock_data):
        return (stock_data / stock_data.shift(20)) - 1

    def plot_momentum(self, stock_data):
        stock_data = self.calculate_momentum(stock_data)
        upper = stock_data.mean() + (2 * stock_data.std())
        lower = stock_data.mean() - (2 * stock_data.std())
        df = pd.DataFrame({self.symbol: stock_data.values,
                                'Upper Momentum': upper,
                                'Lower Momentum': lower},
                                index=stock_data.index)
        plt.clf()
        plt.figure(figsize=(20, 5))
        df[self.symbol].plot()
        df['Upper Momentum'].plot(color='red', linestyle='--')
        df['Lower Momentum'].plot(color='red', linestyle='--')
        plt.title('JPM Momentum with 20-Day Window')
        plt.legend(['Momentum'])
        plt.xlabel('Date')
        plt.ylabel('Momentum')
        plt.savefig('images/momentum.png')

    def calculate_ema(self, stock_data):
        return stock_data.ewm(span=20).mean()

    def plot_ema(self, stock_data):
        ema = self.calculate_ema(stock_data).values
        df = pd.DataFrame({self.symbol: stock_data.values,
                                'EMA': ema},
                                index=stock_data.index)
        df['price_ema'] = df[self.symbol] / df['EMA']
        plt.clf()
        plt.figure(figsize=(20, 5))
        df.plot()
        plt.title('JPM Price/EMA with 20-Day Window')
        plt.legend(['JPM', 'EMA', 'Price/EMA'])
        plt.xlabel('Date')
        plt.ylabel('Price/EMA')
        plt.savefig('images/ema.png')

    def calculate_ppo(self, stock_data):
        fast = stock_data.ewm(span=12).mean()
        slow = stock_data.ewm(span=26).mean()
        return ((fast - slow) / slow) * 100

    def plot_ppo(self, stock_data):
        ppo = pd.Series(self.calculate_ppo(stock_data).values, index=stock_data.index)
        plt.clf()
        plt.figure(figsize=(20, 5))
        ppo.plot()
        plt.legend(['PPO (%)'])
        plt.xlabel('Date')
        plt.ylabel('PPO (%)')
        plt.title('Price Percentage Oscillator\n12-Day EMA - 26-Day EMA')
        plt.savefig('images/ppo.png')

    def calculate_cci(self, stock_data):
        return (stock_data - stock_data.rolling(window=14).mean()) / (0.015 * stock_data.rolling(window=14).std())

    def plot_cci(self, stock_data):
        cci = self.calculate_cci(stock_data).values
        df = pd.DataFrame({self.symbol: stock_data.values,
                                'CCI': cci},
                                index=stock_data.index)
        df['CCI_upper'] = df['CCI'].mean() + (1 * df['CCI'].std())
        df['CCI_lower'] = df['CCI'].mean() - (1 * df['CCI'].std())
        plt.clf()
        plt.figure(figsize=(20, 5))
        df['CCI'].plot()
        df['CCI_upper'].plot(color='red', linestyle='--')
        df['CCI_lower'].plot(color='red', linestyle='--')
        plt.legend(['CCI'])
        plt.xlabel('Date')
        plt.ylabel('CCI')
        plt.title('Commodity Channel Index with 14-Day Window')
        plt.savefig('images/cci.png')

    def plot_stock_data(self, stock_data):
        plt.clf()
        plt.figure(figsize=(20, 5))
        stock_data.plot()
        plt.title('JPM Stock Data')
        plt.legend(['JPM'])
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.savefig('images/stock_data.png')


if __name__ == "__main__":
    ind = Indicators()
    stock_data = ind.load_stock_data('JPM', dt.datetime(2008, 1, 1), dt.datetime(2009,12,31))
    normalized_data = stock_data / stock_data.iloc[0]
    ind.plot_bollinger(normalized_data)
    ind.plot_momentum(normalized_data)
    ind.plot_ema(normalized_data)
    ind.plot_ppo(stock_data)
    ind.plot_cci(stock_data)
    ind.plot_stock_data(normalized_data)
