import baostock as bs
import pandas as pd
import os
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# 修改为实际日期
START_DATE = "2025-01-01"  # 改为实际日期
END_DATE = datetime.now().strftime("%Y-%m-%d")


def get_all_codes():
    """获取所有股票代码"""
    lg = bs.login()
    print(f"Login response: {lg.error_code} - {lg.error_msg}")

    if lg.error_code != '0':
        print("Login failed!")
        return []

    rs = bs.query_all_stock()
    print(f"Query all stock response: {rs.error_code} - {rs.error_msg}")

    codes = []
    count = 0
    while (rs.error_code == '0') & rs.next():
        code = rs.get_row_data()[0]
        # 过滤沪深股票
        if code.startswith(("sh.", "sz.")):
            codes.append(code)
            count += 1

    bs.logout()
    print(f"Total qualified codes found: {count}")

    if count > 0:
        print(f"Sample codes: {codes[:5]}")
    else:
        print("No codes found! Check the query result.")

    return codes


def fetch_stock_data(code, outdir="data"):
    """获取单只股票数据"""
    os.makedirs(outdir, exist_ok=True)

    lg = bs.login()
    if lg.error_code != '0':
        print(f"Login failed for {code}: {lg.error_msg}")
        return code

    print(f"Fetching data for {code} from {START_DATE} to {END_DATE}")

    rs = bs.query_history_k_data_plus(
        code,
        "date,code,open,high,low,close,volume,amount,turn,pctChg",
        start_date=START_DATE,
        end_date=END_DATE,
        frequency="d",
        adjustflag="2"
    )

    print(f"Query response for {code}: {rs.error_code} - {rs.error_msg}")

    rows = []
    if rs.error_code == '0':
        while rs.next():
            rows.append(rs.get_row_data())
    else:
        print(f"Query failed for {code}: {rs.error_msg}")

    bs.logout()

    if not rows:
        print(f"No data retrieved for {code}")
        return code

    # 创建DataFrame
    df = pd.DataFrame(rows, columns=rs.fields)
    print(f"Retrieved {len(df)} rows for {code}")

    # 数据类型转换
    numeric_columns = ['open', 'high', 'low', 'close', 'volume', 'amount', 'turn', 'pctChg']
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # 清理数据
    df_clean = df.dropna()

    if len(df_clean) == 0:
        print(f"No valid data after cleaning for {code}")
        return code

    # 保存文件
    filename = f"{outdir}/{code.replace('.', '_')}.parquet"
    df_clean.to_parquet(filename)
    print(f"✅ Successfully saved {len(df_clean)} rows to {filename}")

    return code


def main():
    """主函数"""
    print("Starting stock data download...")
    print(f"Date range: {START_DATE} to {END_DATE}")

    codes = get_all_codes()

    if not codes:
        print("No stock codes found. Exiting.")
        return

    print(f"Starting download for {len(codes)} stocks...")

    # 限制并发数量，避免被封IP
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(fetch_stock_data, code) for code in codes[:50]]  # 先测试前50只

        completed = 0
        for future in as_completed(futures):
            try:
                result = future.result()
                completed += 1
                print(f"Progress: {completed}/{len(futures)} - Downloaded {result}")
            except Exception as e:
                print(f"Error downloading: {e}")

    print("Download completed!")

if __name__ == "__main__":
    main()