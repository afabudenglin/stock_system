# app.py
import os
import glob
import joblib
import numpy as np
import pandas as pd
import torch
from flask import Flask, render_template, request, jsonify
from stk_data import get_stock_data, add_technical_features
from model import TransformerTimeSeries
from datetime import datetime, timedelta
from llm_module import call_large_model
from sklearn.metrics import silhouette_score

app = Flask(__name__)

# 模型参数
SEQ_LENGTH = 20
PRED_LENGTH = 3
D_MODEL = 64

# 加载模型和缩放器
scaler = None
model_files = []


def load_models():
    """加载模型和缩放器"""
    global scaler, model_files

    # 加载缩放器
    scaler_path = 'models/scaler.save'
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        print("✅ 缩放器加载成功")
    else:
        print("❌ 缩放器文件不存在，请先运行 train.py")

    # 加载模型文件
    model_files = sorted(glob.glob('models/best_model_seed*.pth'))
    if model_files:
        print(f"✅ 找到 {len(model_files)} 个模型文件")
    else:
        print("❌ 未找到模型文件，请先运行 train.py")


# 应用启动时加载模型
load_models()


def build_scaled_df(df):
    """构建标准化数据框"""
    df2 = add_technical_features(df)
    df2 = df2.dropna().reset_index(drop=True)
    feature_cols = ['open', 'high', 'low', 'close', 'volume', 'ma5', 'ma10', 'ma20',
                    'vol_ma5', 'vol_ma10', 'rsi_14', 'bb_upper', 'bb_lower', 'dow', 'day']

    if scaler is None:
        raise RuntimeError('缩放器缺失，请先训练模型')

    scaled = scaler.transform(df2[feature_cols].values)
    scaled_df = pd.DataFrame(scaled, columns=feature_cols)
    scaled_df['date'] = df2['date'].values
    scaled_df['log_close'] = df2['log_close'].values

    return scaled_df, feature_cols


def ensemble_predict(scaled_df, feature_cols):
    """集成模型预测"""
    X = scaled_df[feature_cols].values[-SEQ_LENGTH:]
    X = X.reshape(1, SEQ_LENGTH, -1).astype('float32')
    preds = []
    device = torch.device('cpu')

    for mf in model_files:
        input_dim = X.shape[2]
        model = TransformerTimeSeries(
            input_dim=input_dim,
            d_model=D_MODEL,
            num_heads=4,
            hidden_dim=128,
            num_layers=3,
            output_dim=PRED_LENGTH,
            seq_len=SEQ_LENGTH
        )
        model.load_state_dict(torch.load(mf, map_location=device))
        model.eval()

        with torch.no_grad():
            p = model(torch.from_numpy(X)).numpy().reshape(-1)
            preds.append(p)

    # 计算平均预测
    mean_pred = np.mean(np.stack(preds, axis=0), axis=0)

    # 重构价格
    last_log = float(scaled_df['log_close'].values[-1])
    future_logs = np.cumsum(mean_pred) + last_log
    prices = np.exp(future_logs)

    return prices.tolist(), mean_pred.tolist()


def validate_stock_code(code):
    """验证股票代码是否在指定范围内"""
    if not code.startswith(('sh.', 'sz.')):
        # 自动添加交易所前缀
        code = ('sh.' + code) if code.startswith('6') else ('sz.' + code)

    # 验证代码格式和范围
    code_num = code[3:]  # 去掉'sh.'或'sz.'前缀
    if code_num.isdigit() and len(code_num) == 6:
        code_int = int(code_num)
        if 1 <= code_int <= 1366:
            return True, code
        else:
            return False, "股票代码不在 sh.000001-sh.001366 或 sz.000001-sz.001366 范围内"
    else:
        return False, "无效的股票代码格式"


@app.route('/')
def index():
    """首页"""
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """股票预测接口"""
    try:
        data = request.get_json() or {}
        code = data.get('code', '').strip()

        if not code:
            return jsonify({'error': '股票代码不能为空'}), 400

        # 验证股票代码
        is_valid, result = validate_stock_code(code)
        if not is_valid:
            return jsonify({'error': result}), 400

        code = result  # 标准化后的代码

        # 获取股票数据（从2025-01-01开始）
        df = get_stock_data(code, start_date='2025-01-01')
        if df is None or len(df) < SEQ_LENGTH + 10:
            return jsonify({'error': '数据不足，请选择其他股票'}), 400

        # 数据预处理和预测
        scaled_df, feature_cols = build_scaled_df(df)
        prices, log_preds = ensemble_predict(scaled_df, feature_cols)

        # 准备K线数据
        kline_df = df.tail(60)
        kline = {
            'dates': kline_df['date'].tolist(),
            'values': [[float(r['open']), float(r['close']), float(r['low']), float(r['high'])]
                       for _, r in kline_df.iterrows()],
            'volumes': kline_df['volume'].astype(float).tolist()
        }

        # 计算未来价格变化
        last_price = float(df['close'].iloc[-1])
        future_list = []
        for i, p in enumerate(prices):
            change = p - (last_price if i == 0 else prices[i - 1])
            change_pct = (change / (last_price if i == 0 else prices[i - 1])) * 100
            future_list.append({
                'date': (datetime.strptime(df['date'].iloc[-1], '%Y-%m-%d') + timedelta(days=i + 1)).strftime(
                    '%Y-%m-%d'),
                'price': float(p),
                'change': float(change),
                'change_pct': float(change_pct)
            })

        result = {
            'code': code,
            'kline': kline,
            'future': future_list,
            'current_price': last_price,
            'success': True
        }

        return jsonify(result)

    except Exception as e:
        print(f"预测错误: {e}")
        return jsonify({'error': f'预测失败: {str(e)}'}), 500


@app.route('/api/llm-analysis', methods=['POST'])
def api_llm_analysis():
    """大模型分析接口"""
    try:
        data = request.get_json() or {}
        code = data.get('code')
        current_price = data.get('current_price')
        future = data.get('future', [])
        kline = data.get('kline', {})

        if not code:
            return jsonify({'error': '股票代码缺失'}), 400

        # 准备数据供大模型分析
        dates = kline.get('dates', [])[-10:]  # 最近10日
        values = kline.get('values', [])[-10:]

        if not dates or not values:
            return jsonify({'error': 'K线数据不足'}), 400

        df_sample = pd.DataFrame({
            'date': dates,
            'open': [v[0] for v in values],
            'close': [v[1] for v in values],
            'pctChg': [0] * min(10, len(values))  # 简化处理
        })

        # 调用大模型
        analysis_text = call_large_model(
            code=code,
            df=df_sample,
            current_price=current_price,
            future=future
        )

        # 基于预测趋势计算概率
        if future:
            price_trend = future[-1]['price'] - current_price
            bull_probability = min(90, max(10, 50 + (price_trend / current_price) * 1000))
            bear_probability = 100 - bull_probability
        else:
            bull_probability = 50
            bear_probability = 50

        return jsonify({
            'analysis': analysis_text,
            'bull_probability': round(bull_probability, 1),
            'bear_probability': round(bear_probability, 1),
            'success': True
        })

    except Exception as e:
        print(f"大模型分析错误: {e}")
        # 返回基础分析作为降级方案
        price_trend = data.get('future', [{}])[-1].get('price', 0) - data.get('current_price', 0)
        trend_text = "上涨" if price_trend > 0 else "下跌"
        bull_prob = 60 if price_trend > 0 else 40

        return jsonify({
            'analysis': f"基于技术分析，股票{data.get('code', '')}预计未来呈现{trend_text}趋势。建议结合市场整体情况进行投资决策。",
            'bull_probability': bull_prob,
            'bear_probability': 100 - bull_prob,
            'success': True
        })


@app.route('/api/clusters', methods=['GET'])
def api_clusters():
    """获取聚类摘要"""
    try:
        cluster_file = "models/universe_clusters.parquet"
        feature_file = "models/universe_features.parquet"

        if not os.path.exists(cluster_file):
            return jsonify({"error": "聚类结果不存在，请先运行 cluster.py"}), 404

        df = pd.read_parquet(cluster_file)
        summary = (
            df.groupby("cluster")
            .agg(size=("code", "count"))
            .reset_index()
            .to_dict(orient="records")
        )

        # 计算轮廓系数
        silhouette_score_value = None
        try:
            if os.path.exists(feature_file):
                feature_df = pd.read_parquet(feature_file)
                # 确保特征数据和聚类数据的股票代码匹配
                merged_df = feature_df.merge(df, on="code", how="inner")
                if len(merged_df) > 1 and len(np.unique(merged_df['cluster'])) > 1:
                    features = merged_df.drop(columns=['code', 'cluster']).values
                    labels = merged_df['cluster'].values
                    silhouette_score_value = round(silhouette_score(features, labels), 4)
        except Exception as e:
            print(f"轮廓系数计算失败: {e}")
            silhouette_score_value = None

        return jsonify({
            "summary": summary,
            "silhouette_score": silhouette_score_value,
            "success": True
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/cluster/<int:cid>', methods=['GET'])
def api_cluster_detail(cid):
    """获取聚类详情"""
    try:
        cluster_file = "models/universe_clusters.parquet"

        if not os.path.exists(cluster_file):
            return jsonify({"error": "聚类结果不存在"}), 404

        df = pd.read_parquet(cluster_file)
        cluster_df = df[df["cluster"] == cid]

        if cluster_df.empty:
            return jsonify({"error": f"聚类 {cid} 不存在"}), 404

        # 获取该聚类的前4个代表性股票代码
        top_codes = cluster_df.head(4)["code"].tolist()

        return jsonify({
            "cluster": cid,
            "codes": top_codes,
            "total_stocks": len(cluster_df),
            "success": True
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/stock-list', methods=['GET'])
def api_stock_list():
    """获取股票列表"""
    try:
        cluster_file = "models/universe_clusters.parquet"

        if not os.path.exists(cluster_file):
            return jsonify({"error": "股票数据不存在"}), 404

        df = pd.read_parquet(cluster_file)
        codes = df["code"].tolist()

        return jsonify({
            "stocks": codes,
            "count": len(codes),
            "success": True
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/system-status', methods=['GET'])
def api_system_status():
    """获取系统状态"""
    cluster_ready = os.path.exists("models/universe_clusters.parquet")
    features_ready = os.path.exists("models/universe_features.parquet")

    status = {
        "model_ready": len(model_files) > 0 and scaler is not None,
        "clustering_ready": cluster_ready,
        "features_ready": features_ready,
        "model_files_count": len(model_files),
        "data_start_date": "2025-01-01",
        "prediction_length": PRED_LENGTH,
        "sequence_length": SEQ_LENGTH,
        "stock_range": "sh.000001-sh.001366 和 sz.000001-sz.001366",
        "success": True
    }
    return jsonify(status)


@app.route('/api/reload-models', methods=['POST'])
def api_reload_models():
    """重新加载模型"""
    try:
        load_models()
        return jsonify({
            "message": "模型重新加载成功",
            "model_count": len(model_files),
            "scaler_loaded": scaler is not None,
            "success": True
        })
    except Exception as e:
        return jsonify({"error": f"重新加载失败: {str(e)}"}), 500


@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': '接口不存在'}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': '服务器内部错误'}), 500


if __name__ == '__main__':
    # ... 其他代码保持不变 ...

    print("=" * 60)
    print("📈 智慧股票 - 智能证券分析系统")  # 修改系统名称
    print("=" * 60)
    print("系统状态检查:")
    # ... 其他状态检查代码保持不变 ...
    print("\n🌐 访问地址: http://localhost:5000")
    print("=" * 60)

    # 启动应用
    app.run(debug=True, host='0.0.0.0', port=5000)