
import datetime as dt
import numpy as np
import pandas as pd
from util import get_data, plot_data

def compute_portvals(
    orders_file="./orders/orders-01.csv",
    start_val=1000000,
    commission=9.95,
    impact=0.005,
):
    """
    Computes the portfolio values.

    :param orders_file: Path of the order file or the file object
    :type orders_file: str or file object
    :param start_val: The starting value of the portfolio
    :type start_val: int
    :param commission: The fixed amount in dollars charged for each transaction (both entry and exit)
    :type commission: float
    :param impact: The amount the price moves against the trader compared to the historical data at each transaction
    :type impact: float
    :return: the result (portvals) as a single-column dataframe, containing the value of the portfolio for each trading day in the first column from start_date to end_date, inclusive.
    :rtype: pandas.DataFrame
    """
    orders_df = pd.read_csv(orders_file)
    target_symbols = list(set(orders_df['Symbol']))
    orders_df['Date'] = orders_df['Date'].apply(lambda x: dt.datetime.strptime(x, '%Y-%m-%d'))
    orders_df.set_index('Date', inplace=True) # setting to index based on lecture. Doesnt really matter.
    orders_df = orders_df.sort_values(by='Date')
    current_stocks = get_data(target_symbols, pd.date_range(orders_df.index[0], orders_df.index[-1]))
    current_stocks.fillna(method='ffill', inplace=True)
    current_stocks.fillna(method='bfill', inplace=True)  # just in case ;)
    trades = pd.DataFrame(data=np.zeros((len(current_stocks), len(target_symbols))), index=current_stocks.index, columns=target_symbols).assign(Current_Value=start_val)
    for i in range(len(orders_df)):
        current_order_date, symbol, shares = orders_df.index[i], orders_df['Symbol'].iloc[i], orders_df['Shares'].iloc[i]
        current_order_date_value = trades.loc[current_order_date, 'Current_Value']
        current_stock_price = current_stocks.loc[current_order_date, symbol]
        cap = shares * current_stock_price  # market cap
        adjusted_with_impact = cap * impact
        match orders_df['Order'].iloc[i]:
            case 'SELL':
                trades.loc[current_order_date:, symbol] = trades.loc[current_order_date, symbol] - shares
                trades.loc[current_order_date:, 'Current_Value'] = current_order_date_value + cap - commission - adjusted_with_impact
            case 'BUY':
                trades.loc[current_order_date:, symbol] = trades.loc[current_order_date, symbol] + shares
                trades.loc[current_order_date:, 'Current_Value'] = current_order_date_value - cap - commission - adjusted_with_impact
            case _:
                pass
    return (trades[target_symbols] * current_stocks[target_symbols]).sum(axis=1) + trades['Current_Value']
