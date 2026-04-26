
import datetime as dt
import numpy as np
import pandas as pd
from util import get_data, plot_data

def compute_portvals(
    trade_df=None,
    symbol='JPM',
    start_val=100000,
    commission=0.00,
    impact=0.00,
):
    """
    Computes the portfolio values.
    """
    orders_df = trade_df.copy(deep=True)
    orders_df['Symbol'] = symbol
    orders_df['Order'] = orders_df['Shares'].apply(lambda x: 'BUY' if x > 0 else 'SELL')
    orders_df['Shares'] = orders_df['Shares'].abs()
    target_symbols = [symbol]

    orders_df = orders_df.sort_index()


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
