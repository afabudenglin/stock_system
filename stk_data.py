# stk_data.py
import baostock as bs
import pandas as pd
import numpy as np
from datetime import datetime

def get_stock_data(code, start_date='2020-01-01'):
    try:
        lg = bs.login()
        if lg.error_code != '0':
            print('baostock login failed:', lg.error_msg)
            return None
        rs = bs.query_history_k_data_plus(code, "date,code,open,high,low,close,volume,amount,turn,pctChg",
                                          start_date=start_date, end_date=datetime.now().strftime('%Y-%m-%d'),
                                          frequency="d", adjustflag="2")
        if rs.error_code != '0':
            print('query failed', rs.error_msg)
            bs.logout()
            return None
        data = []
        while (rs.error_code == '0') & rs.next():
            data.append(rs.get_row_data())
        df = pd.DataFrame(data, columns=rs.fields)
        bs.logout()
        for c in ['open','high','low','close','volume','amount','turn','pctChg']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df = df.dropna().sort_values('date').reset_index(drop=True)
        return df
    except Exception as e:
        print('error', e)
        return None

# technical features
def add_technical_features(df):
    df = df.copy()
    df['log_close'] = np.log(df['close'])
    df['ret_1'] = df['log_close'].diff()  # 1-day log return
    df['ma5'] = df['close'].rolling(5).mean()
    df['ma10'] = df['close'].rolling(10).mean()
    df['ma20'] = df['close'].rolling(20).mean()
    df['vol_ma5'] = df['volume'].rolling(5).mean()
    df['vol_ma10'] = df['volume'].rolling(10).mean()
    df['rsi_14'] = compute_rsi(df['close'], 14)
    df['bb_upper'], df['bb_lower'] = bollinger_bands(df['close'], 20)
    df['dow'] = pd.to_datetime(df['date']).dt.weekday
    df['day'] = pd.to_datetime(df['date']).dt.day
    df = df.dropna().reset_index(drop=True)
    return df

def compute_rsi(series, period=14):
    delta = series.diff().fillna(0)
    up = delta.clip(lower=0)
    down = -1*delta.clip(upper=0)
    ma_up = up.rolling(period).mean()
    ma_down = down.rolling(period).mean()
    rs = ma_up / (ma_down + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def bollinger_bands(series, window=20, num_std=2):
    ma = series.rolling(window).mean()
    std = series.rolling(window).std()
    upper = ma + num_std * std
    lower = ma - num_std * std
    return upper, lower