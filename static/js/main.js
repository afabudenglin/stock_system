// 绘制K线图
function renderKlineChart(kline, currentPrice) {
  const chart = echarts.init(document.getElementById("klineChart"));
  const option = {
    title: {
      text: `K线图（最近60日） - 当前价: ${currentPrice}`,
      textStyle: { color: "#fff", fontSize: 14 }
    },
    backgroundColor: "transparent",
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'cross' }
    },
    legend: {
      data: ['K线', '成交量'],
      textStyle: { color: '#ccc' }
    },
    grid: [
      {
        left: '10%',
        right: '8%',
        top: '18%',
        height: '60%'
      },
      {
        left: '10%',
        right: '8%',
        top: '80%',
        height: '16%'
      }
    ],
    xAxis: [
      {
        type: 'category',
        data: kline.dates,
        scale: true,
        boundaryGap: false,
        axisLine: { onZero: false },
        axisLabel: { color: '#ccc' },
        splitLine: { show: false }
      },
      {
        type: 'category',
        gridIndex: 1,
        data: kline.dates,
        axisLabel: { show: false },
        axisLine: { show: false },
        axisTick: { show: false }
      }
    ],
    yAxis: [
      {
        scale: true,
        splitArea: { show: true },
        axisLabel: { color: '#ccc' }
      },
      {
        gridIndex: 1,
        splitNumber: 3,
        axisLabel: { show: false },
        axisLine: { show: false },
        axisTick: { show: false },
        splitLine: { show: false }
      }
    ],
    dataZoom: [
      {
        type: 'inside',
        start: 80,
        end: 100
      }
    ],
    series: [
      {
        name: 'K线',
        type: 'candlestick',
        data: kline.values,
        itemStyle: {
          color: '#ef5350',
          color0: '#26a69a',
          borderColor: '#ef5350',
          borderColor0: '#26a69a'
        }
      },
      {
        name: '成交量',
        type: 'bar',
        xAxisIndex: 1,
        yAxisIndex: 1,
        data: kline.volumes.map((volume, index) => {
          const value = kline.values[index];
          return {
            value: volume,
            itemStyle: {
              color: value[1] > value[0] ? '#ef5350' : '#26a69a'
            }
          };
        })
      }
    ]
  };
  chart.setOption(option);
}

// 绘制预测对比图
function renderPredictionChart(currentData, futureData) {
  const chart = echarts.init(document.getElementById("predChart"));

  const dates = currentData.dates.slice(-20); // 最近20日
  const truePrices = currentData.values.map(v => v[1]).slice(-20); // 收盘价
  const futureDates = futureData.map(f => f.date);
  const futurePrices = futureData.map(f => f.price);

  const option = {
    title: {
      text: "真实值 vs 预测值对比",
      textStyle: { color: "#fff", fontSize: 14 }
    },
    backgroundColor: "transparent",
    tooltip: {
      trigger: 'axis',
      formatter: function(params) {
        let result = params[0].axisValue + '<br/>';
        params.forEach(param => {
          const value = param.value.toFixed(2);
          const seriesName = param.seriesName;
          const color = param.color;
          result += `<span style="display:inline-block;margin-right:5px;border-radius:10px;width:9px;height:9px;background-color:${color};"></span>`;
          result += `${seriesName}: ${value}元<br/>`;
        });
        return result;
      }
    },
    legend: {
      data: ['历史真实值', '未来预测值'],
      textStyle: { color: '#ccc' },
      top: '10%'
    },
    xAxis: {
      type: 'category',
      data: [...dates, ...futureDates],
      axisLabel: {
        color: '#ccc',
        rotate: 45
      }
    },
    yAxis: {
      type: 'value',
      axisLabel: { color: '#ccc' },
      splitLine: {
        lineStyle: {
          color: 'rgba(255,255,255,0.1)'
        }
      }
    },
    series: [
      {
        name: '历史真实值',
        type: 'line',
        data: [...truePrices, ...Array(futureDates.length).fill(null)],
        smooth: true,
        lineStyle: { color: '#5470c6', width: 3 },
        symbol: 'circle',
        symbolSize: 6
      },
      {
        name: '未来预测值',
        type: 'line',
        data: [...Array(dates.length-1).fill(null), truePrices[truePrices.length-1], ...futurePrices],
        smooth: true,
        lineStyle: {
          color: '#ee6666',
          width: 3,
          type: 'dashed'
        },
        symbol: 'circle',
        symbolSize: 6
      }
    ]
  };
  chart.setOption(option);
}

// ============ 股票预测功能 ============
async function predictStock() {
  const codeInput = document.getElementById("stockCode");
  let code = codeInput.value.trim();
  if (!code) {
    alert("请输入股票代码！");
    codeInput.focus();
    return;
  }

  // 标准化股票代码格式
  if (!code.startsWith('sh.') && !code.startsWith('sz.')) {
    code = code.startsWith('6') ? 'sh.' + code : 'sz.' + code;
  }

  document.getElementById("stockCodeDisplay").textContent = code;
  document.getElementById("llmAnalysis").innerHTML = "⏳ 正在分析中，请稍候...";
  document.getElementById("predList").innerHTML = "";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code })
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "预测失败");
    }

    // 更新界面数据
    document.getElementById("currentPrice").textContent = `当前价: ${data.current_price.toFixed(2)}元`;

    // 渲染图表
    renderKlineChart(data.kline, data.current_price.toFixed(2));
    renderPredictionChart(data.kline, data.future);

    // 生成预测列表
    const predHTML = data.future.map(f => `
      <div class="pred-item">
        <div style="font-size:12px;color:#96a1b3;">${f.date}</div>
        <div style="font-weight:bold;margin:4px 0;">${f.price.toFixed(2)}元</div>
        <div style="font-size:12px;color:${f.change_pct >= 0 ? '#26a69a' : '#ef5350'}">
          ${f.change_pct >= 0 ? '📈' : '📉'} ${f.change_pct.toFixed(2)}%
        </div>
      </div>
    `).join('');

    document.getElementById("predList").innerHTML = predHTML;

    // 调用大模型分析
    await generateLLMAnalysis(code, data);

  } catch (error) {
    console.error("预测错误:", error);
    document.getElementById("llmAnalysis").innerHTML =
      `<div style="color:#ef5350;">❌ 预测失败: ${error.message}</div>`;
  }
}

// ============ 大模型分析生成 ============
async function generateLLMAnalysis(code, data) {
  try {
    const response = await fetch("/api/llm-analysis", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        code: code,
        current_price: data.current_price,
        future: data.future,
        kline: data.kline
      })
    });

    const result = await response.json();

    if (response.ok) {
      document.getElementById("llmAnalysis").innerHTML = `
        <div style="color:#00b7ff;font-weight:bold;">🤖 AI分析报告:</div>
        <div style="margin-top:8px;line-height:1.4;">${result.analysis}</div>
        <div style="margin-top:8px;font-size:12px;color:#96a1b3;">
          看涨概率: <span style="color:#26a69a;">${result.bull_probability}%</span> | 
          看跌概率: <span style="color:#ef5350;">${result.bear_probability}%</span>
        </div>
      `;
    } else {
      throw new Error(result.error || "分析生成失败");
    }
  } catch (error) {
    document.getElementById("llmAnalysis").innerHTML = `
      <div style="color:#ffa726;">⚠️ 智能分析暂不可用，使用基础分析:</div>
      <div style="margin-top:8px;font-size:13px;">
        基于技术指标分析，未来3日预计${data.future[data.future.length-1].price > data.current_price ? '上涨' : '下跌'}趋势，
        请结合市场情况综合判断。
      </div>
    `;
  }
}

// ============ 聚类展示功能 ============
async function loadClusters() {
  try {
    const response = await fetch("/api/clusters");
    const data = await response.json();
    const container = document.getElementById("clusterSummary");

    if (!data.summary || data.summary.length === 0) {
      container.innerHTML = "<div style='color:#96a1b3;text-align:center;'>暂无聚类数据，请先运行特征提取和聚类算法</div>";
      return;
    }

    // 显示聚类统计
    const totalStocks = data.summary.reduce((sum, cluster) => sum + cluster.size, 0);
    document.getElementById("clusterStats").innerHTML = `
      <p>总股票数: ${totalStocks}</p>
      <p>聚类数量: ${data.summary.length}</p>
      <p>轮廓系数: ${data.silhouette_score || '--'}</p>
    `;

    // 生成聚类卡片
    container.innerHTML = data.summary.map(cluster => `
      <div class="cluster-card" style="background:rgba(255,255,255,0.05);border-radius:8px;padding:12px;margin:8px 0;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <div>
            <strong>类别 ${cluster.cluster}</strong>
            <span style="color:#96a1b3;font-size:12px;margin-left:8px;">${cluster.size}只股票</span>
          </div>
          <button onclick="showClusterDetail(${cluster.cluster})" 
                  style="background:#00b7ff;border:none;border-radius:6px;padding:4px 8px;color:white;font-size:12px;cursor:pointer;">
            查看代表股票
          </button>
        </div>
        <div id="cluster-${cluster.cluster}" class="cluster-detail" style="margin-top:8px;"></div>
      </div>
    `).join('');

  } catch (error) {
    console.error("加载聚类失败:", error);
    document.getElementById("clusterSummary").innerHTML =
      "<div style='color:#ef5350;'>❌ 加载聚类结果失败</div>";
  }
}

async function showClusterDetail(cid) {
  try {
    document.getElementById("selectedCluster").textContent = `类别 ${cid}`;
    const detailContainer = document.getElementById("clusterDetail");
    detailContainer.innerHTML = "⏳ 加载中...";

    const response = await fetch(`/api/cluster/${cid}`);
    const data = await response.json();

    if (!data.codes || data.codes.length === 0) {
      detailContainer.innerHTML = "<div style='color:#96a1b3;'>该类别暂无股票数据</div>";
      return;
    }

    detailContainer.innerHTML = `
      <div style="margin-bottom:12px;color:#96a1b3;font-size:13px;">
        点击股票代码进行预测分析:
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:8px;">
        ${data.codes.map(code => `
          <div onclick="selectStock('${code}')" 
               style="background:rgba(0,183,255,0.2);border:1px solid #00b7ff;border-radius:6px;padding:6px 12px;cursor:pointer;transition:all 0.3s;">
            ${code}
          </div>
        `).join('')}
      </div>
    `;

  } catch (error) {
    console.error("加载类别详情失败:", error);
    document.getElementById("clusterDetail").innerHTML =
      "<div style='color:#ef5350;'>❌ 加载类别详情失败</div>";
  }
}

function selectStock(code) {
  document.getElementById("stockCode").value = code;
  predictStock();
}

// 页面加载时初始化
document.addEventListener('DOMContentLoaded', function() {
  loadClusters();
});