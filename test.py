import baostock as bs
import pandas as pd
import os
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# 使用真实日期
START_DATE = "2025-01-01"
END_DATE = "2025-11-07"


def get_all_codes():
    """获取sh.000001到sh.001366和sz.000001到sz.001366范围内的股票"""
    lg = bs.login()
    if lg.error_code != '0':
        print(f"登录失败: {lg.error_msg}")
        return []

    # 获取所有股票
    rs = bs.query_stock_basic()
    print(f"query_stock_basic响应: {rs.error_code} - {rs.error_msg}")

    all_codes = []
    if rs.error_code == '0':
        while rs.next():
            row_data = rs.get_row_data()
            if row_data and len(row_data) > 0:
                code = row_data[0]  # 股票代码
                code_name = row_data[1] if len(row_data) > 1 else "N/A"  # 股票名称
                all_codes.append((code, code_name))

    bs.logout()

    print(f"原始股票数量: {len(all_codes)}")

    # 过滤代码：只保留sh.000001到sh.001366和sz.000001到sz.001366范围内的股票
    filtered_codes = []
    for code, name in all_codes:
        # 标准化代码格式
        if code.startswith('sh.') or code.startswith('sz.'):
            code_num = code[3:]  # 去掉'sh.'或'sz.'前缀
            formatted_code = code
        elif code.startswith('sh') or code.startswith('sz'):
            code_num = code[2:]  # 去掉'sh'或'sz'前缀
            formatted_code = f"{code[:2]}.{code[2:]}"
        else:
            code_num = code
            # 根据代码前缀判断交易所
            if code.startswith('6'):
                formatted_code = f"sh.{code}"
            else:
                formatted_code = f"sz.{code}"

        # 检查是否为6位数字且在目标范围内
        if code_num.isdigit() and len(code_num) == 6:
            code_int = int(code_num)
            if 1 <= code_int <= 1366:
                filtered_codes.append(formatted_code)
                print(f"包含股票: {formatted_code} - {name}")

    print(f"过滤后股票数量: {len(filtered_codes)}")
    return filtered_codes


def get_manual_codes():
    """手动创建sh.000001到sh.001366和sz.000001到sz.001366范围内的股票代码列表"""
    codes = []

    # 添加sh.000001到sh.001366
    for i in range(1, 1367):
        code_str = f"{i:06d}"  # 格式化为6位数字
        codes.append(f"sh.{code_str}")

    # 添加sz.000001到sz.001366
    for i in range(1, 1367):
        code_str = f"{i:06d}"  # 格式化为6位数字
        codes.append(f"sz.{code_str}")

    print(f"手动创建股票代码数量: {len(codes)}")
    print(f"示例代码: {codes[:10]} ... {codes[-10:]}")
    return codes


def fetch_stock_data(code, outdir="data"):
    """获取单只股票数据"""
    os.makedirs(outdir, exist_ok=True)

    lg = bs.login()
    if lg.error_code != '0':
        print(f"登录失败: {lg.error_msg}")
        return code

    print(f"正在获取 {code} 的数据...")

    rs = bs.query_history_k_data_plus(
        code,
        "date,code,open,high,low,close,volume,amount,turn,pctChg",
        start_date=START_DATE,
        end_date=END_DATE,
        frequency="d",
        adjustflag="2"
    )

    if rs.error_code != '0':
        print(f"查询失败 {code}: {rs.error_msg}")
        bs.logout()
        return code

    rows = []
    while rs.next():
        rows.append(rs.get_row_data())

    bs.logout()

    if not rows:
        print(f"没有获取到 {code} 的数据")
        return code

    # 处理数据
    df = pd.DataFrame(rows, columns=rs.fields)

    # 转换数据类型
    numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'amount', 'turn', 'pctChg']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna()

    if len(df) == 0:
        print(f"{code} 数据清洗后为空")
        return code

    # 保存文件
    filename = f"{outdir}/{code.replace('.', '_')}.parquet"
    df.to_parquet(filename)
    print(f"✅ 成功保存 {code}: {len(df)} 条记录")

    return code


def main():
    print("开始下载股票数据...")
    print(f"时间范围: {START_DATE} 到 {END_DATE}")
    print("股票范围: sh.000001 到 sh.001366 和 sz.000001 到 sz.001366")

    # 尝试获取股票代码
    codes = get_all_codes()

    # 如果自动获取失败，使用手动创建
    if not codes:
        print("自动获取失败，使用手动创建代码列表...")
        codes = get_manual_codes()

    if not codes:
        print("没有找到股票代码，退出程序")
        return

    print(f"开始下载 {len(codes)} 只股票的数据...")

    # 创建数据目录
    os.makedirs("data", exist_ok=True)

    # 使用单线程下载，避免并发问题
    success_count = 0
    for code in codes:
        try:
            result = fetch_stock_data(code)
            if result:
                success_count += 1
        except Exception as e:
            print(f"下载 {code} 时出错: {e}")

    print(f"下载完成！成功下载 {success_count}/{len(codes)} 只股票的数据")


if __name__ == "__main__":
    main()