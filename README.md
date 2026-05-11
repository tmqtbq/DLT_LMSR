# 大乐透 LMSR 概率建模系统

> **诚实声明**:中国体彩大乐透采用机械摇号的均匀随机抽样(前区 5/35、后区 2/12)。
> **历史开奖在理论上对下一期没有预测力**,任何号称"稳定中奖"的系统都无法取得统计上的正期望。
> 本项目是一个 **统计分析与组合推荐工具**,用途是:
> - 学习/演示如何把 LMSR(对数市场评分规则)的 softmax 定价机制迁移到号码概率建模;
> - 对历史数据做特征工程并输出"隐含概率分布";
> - 通过 KL 散度检测该分布与均匀先验之间的偏离(即论文中的 *inefficiency signal*);
> - 用滚动窗口回测诚实地和随机基线作对比。
>
> 它 **不能** 让你预测中奖号码。请勿用于赌博决策。

---

## 项目结构

```
tmqtbq/
├── src/dlt_lmsr/
│   ├── __init__.py
│   ├── fetcher.py        # 数据抓取(500彩票网),失败回退到合成数据
│   ├── storage.py        # CSV 持久化与加载
│   ├── features.py       # 频率/遗漏/热度/奇偶/大小/区间等特征
│   ├── lmsr.py           # LMSR 核心:cost / price(softmax) / trade cost / KL
│   ├── model.py          # 特征 → q 向量 → 隐含概率
│   ├── predictor.py      # Top-K / 采样 / 低效套利 三种组合策略
│   ├── backtest.py       # 滚动窗口回测,对比随机基线
│   └── cli.py            # click 命令行入口
├── data/                 # 历史开奖 CSV 缓存(gitignore)
├── reports/              # 回测报告产物
├── pyproject.toml
└── requirements.txt
```

## 快速开始

```bash
pip install -e .

# 1. 抓取历史(失败会自动生成合成数据,保证 demo 可跑)
dlt fetch --pages 40 --out data/history.csv

# 2. 特征分析
dlt analyze --input data/history.csv

# 3. 预测下一期(三种策略)
dlt predict --input data/history.csv --strategy topk
dlt predict --input data/history.csv --strategy sample
dlt predict --input data/history.csv --strategy inefficiency

# 4. 滚动窗口回测
dlt backtest --input data/history.csv --window 200 --strategy topk
```

## LMSR 核心公式(对应论文图)

成本函数:
```
C(q) = b · ln( Σ_i exp(q_i / b) )
```
价格(softmax):
```
p_i(q) = ∂C/∂q_i = exp(q_i / b) / Σ_j exp(q_j / b)
```
一笔交易的成本:
```
Cost = C(q_1, ..., q_i + δ, ..., q_n) - C(q_1, ..., q_i, ..., q_n)
```
低效信号(与均匀先验的 KL 散度):
```
I(p || u) = Σ_i p_i · ln(p_i / (1/n)) = ln(n) + Σ_i p_i · ln(p_i)
```

我们把 `q_i` 定义为 **号码 i 的综合特征得分**(标准化后),
用 `b` 作为温度参数控制分布陡峭度,
再用 `I(p||u)` 衡量某一期特征有多"偏离随机"。
