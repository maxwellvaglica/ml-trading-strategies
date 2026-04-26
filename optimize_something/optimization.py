

import datetime as dt

import numpy as np

import matplotlib.pyplot as plt
import pandas as pd
from util import get_data, plot_data
import scipy.optimize as spo

def get_sharpe_ratio(allocs, prices):
    prices = prices / prices.iloc[0]  # normalize (from lecture)
    portfolio_value = prices * allocs  # calculate allocated data
    portfolio_value = portfolio_value.sum(axis=1)  # calulate portfolio value
    daily_returns = (portfolio_value[1:] / portfolio_value[:-1].values) - 1  # calculate daily returns (from lecture)
    avg_daily_return = daily_returns.mean()
    std_daily_return = daily_returns.std(ddof=1)
    sharpe_ratio = np.sqrt(252) * (avg_daily_return / std_daily_return)  # k=252
    return sharpe_ratio * -1  # multiply by negative 1 to evalute for best sharp ratio (per lecture)

def optimize_portfolio(
    sd=dt.datetime(2008, 1, 1),
    ed=dt.datetime(2009, 1, 1),
    syms=["GOOG", "AAPL", "GLD", "XOM", "IBM"],
    gen_plot=False,
):
    """
    This function should find the optimal allocations for a given set of stocks. You should optimize for maximum Sharpe
    Ratio. The function should accept as input a list of symbols as well as start and end dates and return a list of
    floats (as a one-dimensional numpy array) that represents the allocations to each of the equities. You can take
    advantage of routines developed in the optional assess portfolio project to compute daily portfolio value and
    statistics.

    :param sd: A datetime object that represents the start date, defaults to 1/1/2008
    :type sd: datetime
    :param ed: A datetime object that represents the end date, defaults to 1/1/2009
    :type ed: datetime
    :param syms: A list of symbols that make up the portfolio (note that your code should support any
        symbol in the data directory)
    :type syms: list
    :param gen_plot: If True, save a comparison plot of the optimized portfolio vs. SPY.
    :type gen_plot: bool
    :return: A tuple containing the portfolio allocations, cumulative return, average daily returns,
        standard deviation of daily returns, and Sharpe ratio
    :rtype: tuple
    """

    # Read in adjusted closing prices for given symbols, date range
    dates = pd.date_range(sd, ed)
    prices_all = get_data(syms, dates).fillna(method='ffill').fillna(method='bfill')  # automatically adds SPY
    prices = prices_all[syms]  # only portfolio symbols
    prices_SPY = prices_all["SPY"]  # only SPY, for comparison later

    allocs = np.full((1, len(syms)), 1/len(syms))  # just start with equal allocation for each stock (required)

    minimization = spo.minimize(get_sharpe_ratio,  # minimization func, f(x)
                                allocs,  # plug in as arg to get_sharpe_ratio, x
                                args=(prices),  # add another arg to get_sharpe_ratio
                                method='SLSQP',
                                bounds=[(0, 1)] * len(syms),  # set bounds between 0 and 1 for allocation of each stock in portfolio (from lecture)
                                constraints={'type': 'eq', 'fun': lambda x: 1 - np.sum(x)})  # 1 minus the sum of all allocations must be 0

    allocs = minimization.x  # retrieve allocation list from minimization
    normalized_data = prices / prices.iloc[0]  # normalize
    allocated_data = normalized_data * allocs
    position_values = allocated_data * 1  # this is 1000000 in the lecture
    portfolio_value = position_values.sum(axis=1)
    cr = (portfolio_value[-1] / portfolio_value[0]) - 1
    daily_returns = (portfolio_value[1:] / portfolio_value[:-1].values) - 1
    adr = daily_returns.mean()
    sddr = daily_returns.std(ddof=1)
    sr = (np.sqrt(252) * (adr / sddr)) * -1

    if gen_plot:
        prices_SPY = prices_SPY / prices_SPY.iloc[0]  # normalize the SPY prices like we did for the symbol prices
        df_temp = pd.concat(
            [portfolio_value, prices_SPY], keys=["Portfolio", "SPY"], axis=1
        )
        plt.plot(df_temp)
        plt.title('Daily Portfolio Value and SPY')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend(['Portfolio', 'SPY'])
        plt.savefig('images/Figure1.png')

    return allocs, cr, adr, sddr, sr


def test_code():
    start_date = dt.datetime(2008, 6, 1)
    end_date = dt.datetime(2009, 6, 1)
    symbols = ['IBM', 'X', 'GLD', 'JPM']

    allocations, cr, adr, sddr, sr = optimize_portfolio(
        sd=start_date, ed=end_date, syms=symbols, gen_plot=True
    )

    print(f"Start Date: {start_date}")
    print(f"End Date: {end_date}")
    print(f"Symbols: {symbols}")
    print(f"Allocations: {allocations}")
    print(f"Sharpe Ratio: {sr}")
    print(f"Volatility (stdev of daily returns): {sddr}")
    print(f"Average Daily Return: {adr}")
    print(f"Cumulative Return: {cr}")


if __name__ == "__main__":
    test_code()
