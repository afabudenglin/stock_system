# evaluate.py
import joblib, numpy as np, glob
from stk_data import get_stock_data, add_technical_features
from model import TransformerTimeSeries
import os
from sklearn.metrics import mean_absolute_error

SEQ_LENGTH = 20
PRED_LENGTH = 3
D_MODEL = 64

def load_model_files():
    return sorted(glob.glob('models/best_model_seed*.pth'))

def prepare(df):
    df2 = add_technical_features(df)
    df2 = df2.dropna().reset_index(drop=True)
    return df2

def main(code='sz.000063'):
    df = get_stock_data(code, start_date='2018-01-01')
    df2 = prepare(df)
    scaler = joblib.load('models/scaler.save')
    feature_cols = ['open','high','low','close','volume','ma5','ma10','ma20','vol_ma5','vol_ma10','rsi_14','bb_upper','bb_lower','dow','day']
    scaled = scaler.transform(df2[feature_cols].values)
    models = load_model_files = load_model_files = sorted(glob.glob('models/best_model_seed*.pth'))
    errors = []
    dirs = []
    for i in range(SEQ_LENGTH, len(df2)-PRED_LENGTH):
        X = scaled[i-SEQ_LENGTH:i].reshape(1, SEQ_LENGTH, -1).astype('float32')
        preds = []
        for mf in models:
            input_dim = X.shape[2]
            model = TransformerTimeSeries(input_dim=input_dim, d_model=D_MODEL, num_heads=4, hidden_dim=128, num_layers=3, output_dim=PRED_LENGTH, seq_len=SEQ_LENGTH)
            model.load_state_dict(__import__('torch').load(mf, map_location='cpu'))
            model.eval()
            with __import__('torch').no_grad():
                p = model(__import__('torch').from_numpy(X)).numpy().reshape(-1)
                preds.append(p)
        mean_pred = np.mean(preds, axis=0)
        last_log = df2['log_close'].values[i-1]
        fut_logs = np.cumsum(mean_pred) + last_log
        fut_prices = np.exp(fut_logs)
        true_prices = df2['close'].values[i:i+PRED_LENGTH]
        errors.append(mean_absolute_error(true_prices, fut_prices))
        dirs.append(((fut_prices[0] - df2['close'].values[i-1]) * (true_prices[0] - df2['close'].values[i-1]) > 0))
    print('MAE mean:', np.mean(errors))
    print('Direction accuracy (day1):', np.mean(dirs))

if __name__ == '__main__':
    main()