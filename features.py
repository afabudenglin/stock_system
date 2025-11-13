import pandas as pd
import numpy as np
from stk_data import compute_rsi, bollinger_bands
from pathlib import Path


def extract_features_for_stock(df):
    close = df['close']
    ret = np.log(close).diff()
    feats = {
        "mean_ret": ret.mean(),
        "std_ret": ret.std(),
        "volatility": close.pct_change().std(),
        "ma5": close.rolling(5).mean().iloc[-1],
        "ma20": close.rolling(20).mean().iloc[-1],
        "rsi14": compute_rsi(close, 14).iloc[-1],
        "bb_width": (bollinger_bands(close, 20)[0] - bollinger_bands(close, 20)[1]).iloc[-1],
        "turn_mean": df['turn'].tail(20).mean(),
    }
    return feats


def build_features(in_dir="data", out_file="models/universe_features.parquet"):
    all_feats = []
    # 只处理sh.000001到sh.001366和sz.000001到sz.001366范围内的股票
    target_codes = []

    # 添加sh.000001到sh.001366
    for i in range(1, 1367):
        code_str = f"{i:06d}"  # 格式化为6位数字
        target_codes.append(f"sh_{code_str}")

    # 添加sz.000001到sz.001366
    for i in range(1, 1367):
        code_str = f"{i:06d}"  # 格式化为6位数字
        target_codes.append(f"sz_{code_str}")

    print(f"目标股票数量: {len(target_codes)}")

    processed_count = 0
    for code_file in target_codes:
        f = Path(in_dir) / f"{code_file}.parquet"
        if f.exists():
            try:
                df = pd.read_parquet(f)
                if len(df) < 30:
                    print(f"跳过 {code_file}: 数据不足30天")
                    continue
                feats = extract_features_for_stock(df)
                # 将文件名转换回标准格式
                feats["code"] = code_file.replace("_", ".")
                all_feats.append(feats)
                processed_count += 1
                if processed_count % 50 == 0:
                    print(f"已处理 {processed_count} 只股票...")
            except Exception as e:
                print(f"处理错误 {f}: {e}")
        else:
            # 不打印不存在的文件，避免输出太多
            pass

    if not all_feats:
        print("没有找到任何有效数据")
        return

    feat_df = pd.DataFrame(all_feats).dropna()
    feat_df.to_parquet(out_file)
    print(f"保存特征到 {out_file}, 包含 {len(feat_df)} 只股票")


if __name__ == "__main__":
    build_features()