# train.py
import os, random, joblib
import numpy as np, pandas as pd, torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
from model import TransformerTimeSeries
from stk_data import get_stock_data, add_technical_features

# hyperparams
SEQ_LENGTH = 20
PRED_LENGTH = 3
D_MODEL = 64
EPOCHS = 30
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
ENSEMBLE_SIZE = 3

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def create_dataset(scaled_df, feature_cols, seq_len=SEQ_LENGTH, pred_len=PRED_LENGTH):
    features = scaled_df[feature_cols].values
    # target: future log_close deltas relative to previous day (i-1 -> i ... )
    targets = []
    X = []
    L = len(scaled_df)
    for i in range(seq_len, L - pred_len + 1):
        X.append(features[i-seq_len:i])
        # target: log_close[i] - log_close[i-1], log_close[i+1] - log_close[i-0], ...
        base = scaled_df['log_close'].values[i-1]
        trg = scaled_df['log_close'].values[i:i+pred_len] - base
        targets.append(trg)
    return np.array(X), np.array(targets)

def train_single_model(X, Y, input_dim, save_path, seed=0):
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TransformerTimeSeries(input_dim=input_dim, d_model=D_MODEL, num_heads=4, hidden_dim=128, num_layers=3, output_dim=PRED_LENGTH, seq_len=SEQ_LENGTH).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = torch.nn.SmoothL1Loss()
    dataset = TensorDataset(torch.FloatTensor(X), torch.FloatTensor(Y))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    best_loss = float('inf')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    for epoch in range(1, EPOCHS+1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb = xb.to(device); yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * xb.size(0)
        avg = total / len(loader.dataset)
        print(f"Seed {seed} Epoch {epoch}/{EPOCHS} train_loss={avg:.6f}")
        if avg < best_loss:
            best_loss = avg
            torch.save(model.state_dict(), save_path)
    return save_path

def main():
    code = 'sz.000063'  # modify to target stock if desired
    print('Fetching data for', code)
    df = get_stock_data(code, start_date='2018-01-01')
    if df is None or len(df) < 200:
        raise RuntimeError('Not enough data to train.')
    df = add_technical_features(df)
    # features (you can add/remove)
    feature_cols = ['open','high','low','close','volume','ma5','ma10','ma20','vol_ma5','vol_ma10','rsi_14','bb_upper','bb_lower','dow','day']
    df = df.dropna().reset_index(drop=True)
    scaler = MinMaxScaler()
    features = df[feature_cols].values
    scaler.fit(features)
    scaled = scaler.transform(features)
    scaled_df = pd.DataFrame(scaled, columns=feature_cols)
    scaled_df['date'] = df['date'].values
    scaled_df['log_close'] = df['log_close'].values
    X, Y = create_dataset(scaled_df, feature_cols, seq_len=SEQ_LENGTH, pred_len=PRED_LENGTH)
    print('Dataset shapes X, Y:', X.shape, Y.shape)
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.save')
    model_paths = []
    for i in range(ENSEMBLE_SIZE):
        path = f'models/best_model_seed{i}.pth'
        print('Training model:', path)
        train_single_model(X, Y, input_dim=X.shape[2], save_path=path, seed=42+i)
        model_paths.append(path)
    print('Training done. Saved models:', model_paths)

if __name__ == '__main__':
    main()