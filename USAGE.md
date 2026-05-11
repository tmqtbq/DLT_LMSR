# 使用指南

本文件是 `README.md` 的补充,给出每个 CLI 命令的完整输入输出样例。

## 免责声明

中国体彩大乐透采用机械摇号的均匀随机抽样。本工具输出的"隐含概率"
与"低效信号"都是概率建模层面的分析结果,**不构成任何博彩建议**。

## 1. fetch — 抓取历史开奖

```
dlt fetch --out data/history.csv --min-count 1000
```

- 优先从 500彩票网 抓取全量(2007 年至今,近 2800+ 期)
- 网络不可达时回退为合成数据(仅供 pipeline 自测)
- 输出 CSV 字段:`issue,date,r1..r5,b1,b2`

## 2. analyze — 特征与隐含概率

```
dlt analyze --input data/history.csv --b 1.0
```

展示:
- 宏观统计:前区奇数均值、大号(>=18)均值、三区均值
- 前区/后区每个号码的隐含概率 Top 10(softmax(q/b))
- KL(p || uniform) 即论文中的 inefficiency signal

## 3. predict — 生成推荐

```
dlt predict --input data/history.csv --strategy topk --n 5 --b 2.0
dlt predict --input data/history.csv --strategy sample --n 5 --seed 42
dlt predict --input data/history.csv --strategy inefficiency --n 3
```

- `topk`: 根据 softmax 概率选最热的 K 个,第 2..N 注用扰动 topk 保证多样性
- `sample`: 按 p 做无放回加权采样
- `inefficiency`: KL 超过阈值时按 topk,否则退回均匀(不建议出票)

## 4. backtest — 滚动窗口回测

```
dlt backtest --input data/history.csv --window 300 --b 1.0 --report reports/bt.csv
```

- 每期:用过去 `window` 期训练,用 topk 对该期做预测
- 同时生成一个均匀随机基线做对照
- 核心指标:前/后区命中均值、对数似然、"2+1"命中率、平均 KL

## 典型 b 的影响

| b | 行为 |
|---|---|
| 0.5 | 分布极度陡峭,几乎 one-hot,高自信低召回 |
| 1.0 | 默认,陡峭,KL 可达 1~2 nat |
| 2.0 | 平缓,接近均匀,但仍保留号码排序 |
| 5.0 | 非常平缓,KL 近似 0 (≈ 认输) |

可用 backtest 针对你的数据做网格搜索。
