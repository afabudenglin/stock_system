# llm_module.py
import os
import re
from pathlib import Path
from typing import Optional
from openai import OpenAI


def call_large_model(code: str, df, current_price: float, future: list, use_deepseek: bool = True,
                     output_file: Optional[str] = None) -> str:
    try:
        # 🔑 在这里填写您的DeepSeek API密钥
        DEEPSEEK_API_KEY = "sk-30ccfde2777b4f6db914de34008d2054"  # 将您的API密钥填写在这里

        # 使用DeepSeek API
        api_key = DEEPSEEK_API_KEY
        base_url = "https://api.deepseek.com"
        model_name = "deepseek-chat"

        if not api_key or api_key == "sk-30ccfde2777b4f6db914de34008d2054":
            raise ValueError("请配置有效的DeepSeek API密钥")

        print(f"使用 DeepSeek API 分析股票 {code}")
        client = OpenAI(api_key=api_key, base_url=base_url)

        # 构建专业的股票分析提示词
        future_text = "\n".join([f"第{i + 1}日: {f['price']:.2f}元 ({f['change_pct']:+.2f}%)"
                                 for i, f in enumerate(future)])

        recent_data = df[['date', 'open', 'close']].tail(10).to_dict(orient='records')

        prompt = f"""你是一名专业的金融证券分析师，请对股票 {code} 进行专业的技术分析。

【基础信息】
- 股票代码: {code}
- 当前价格: {current_price:.2f}元
- 数据期间: 最近10个交易日

【预测数据】
{future_text}

【近期走势】
{recent_data}

请从以下几个方面给出专业分析：
1. 趋势判断：明确给出上涨/下跌/震荡的判断及置信度
2. 技术分析：基于价格走势、成交量等指标分析
3. 风险提示：指出潜在风险和不确定性因素
4. 操作建议：给出具体的投资建议和仓位管理策略

要求：分析专业客观，语言简洁明了，重点突出，字数控制在200字以内。"""

        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system",
                 "content": "你是一名专业的证券分析师，擅长股票技术分析和投资建议。请用专业但易懂的语言进行分析。"},
                {"role": "user", "content": prompt},
            ],
            stream=False,
            max_tokens=800,
            temperature=0.7
        )

        text = response.choices[0].message.content.strip()

        # 清理Markdown格式
        match = re.search(r"```markdown\s*(.*?)\s*```", text, re.S | re.I)
        result_text = match.group(1).strip() if match else text

        if output_file:
            Path(output_file).write_text(result_text, encoding="utf-8")

        print("✅ 大模型分析完成")
        return result_text

    except Exception as e:
        print(f"[LLM 调用失败] {e}")
        # 返回本地生成的降级分析
        return generate_local_analysis(code, current_price, future, df)


def generate_local_analysis(code: str, current_price: float, future: list, df) -> str:
    """本地规则生成分析（降级方案）"""
    # 基于技术指标生成简单分析
    if future:
        price_trend = future[-1]['price'] - current_price
        trend_direction = "上涨" if price_trend > 0 else "下跌"
        trend_strength = "强势" if abs(price_trend / current_price) > 0.03 else "温和"

        # 计算简单指标
        if len(df) >= 5:
            recent_closes = [row['close'] for row in df[['date', 'close']].tail(5).to_dict(orient='records')]
            volatility = (max(recent_closes) - min(recent_closes)) / current_price * 100
        else:
            volatility = 0

        analysis = f"""
## {code} 技术分析报告

### 📈 趋势判断
基于模型预测，预计未来3日呈现{trend_direction}趋势，{trend_strength}{trend_direction}可能性较大。

### 🔍 技术面分析
- 当前价格: {current_price:.2f}元
- 3日目标价: {future[-1]['price']:.2f}元
- 预期收益率: {future[-1]['change_pct']:+.2f}%
- 近期波动率: {volatility:.1f}%

### ⚠️ 风险提示
1. 市场整体情绪影响
2. 宏观经济政策变化
3. 行业板块轮动风险
4. 个股基本面变化

### 💡 投资建议
建议采取分批建仓策略，控制单只股票仓位不超过总资金的10%。
"""
    else:
        analysis = f"""
## {code} 基础分析报告
当前价格: {current_price:.2f}元

受限于数据，建议结合更多技术指标和基本面信息进行综合判断。
关注成交量变化、均线系统支撑压力位等关键指标。
"""

    return analysis