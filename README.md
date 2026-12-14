## GPT-2 small: Global G6 and STE comparison

See [small_experiments/README.md](small_experiments/README.md) for fixed parameters, STE reference results, paired evaluation, input paths, and the complete Global training log.

- [Global G6 training script](small_experiments/global/train_global.py): primal-first, LR `6e-4`, WD `0.5`, L1 `0.03/0.03`, min_lr `0`, Fisher/LR warmup `50/50`; best periodic-mix validation loss **3.514864** at step 4800.
- [Global G6 original log](small_experiments/global/train-original.log).
- STE reference: random shared periodic phase 15, LR `1e-3`, WD `0.3`; best validation loss **3.519908**. Settings and evaluation are documented in the linked README; STE source is not included.

Run `python -u small_experiments/global/train_global.py` without additional configuration flags. Keep adjacent custom modules and prepare the external dataset and floating-point initialization checkpoint described in the README.

## Original XL commands


# GPT-2 XL：mid298_global 与 STE 15000 对照

## 配置

| 参数 | mid298_global | STE 15000 |
|---|---|---|
| 模型 | GPT-2 XL，48层 / 25 heads / 宽度1600，1555.97M 参数 | 相同 |
| 初始化 | FineWeb 浮点5000步权重 | 同一个浮点起点 |
| 训练步数 | 15000（前500步为冻结权重的 Fisher 累积，实际14500次更新） | 15000 次优化器更新 |
| LR / min_lr | **1e-4 / ≈1e-5** | **7e-5 / 0** ||
| WD | 0.1 | 0.1 |
| L1 s1 / s2 | **0.1 / 0.1** | 不适用 |
| λ 对偶 | dual_lr 0.05，λ_max 30，关闭暂停 | 不适用 |
| pull_shape | tran_grid | 不适用 |
| Budget 起 / 中 / 末 | 3.03 / 2.98 / 2.99 | 不适用 |
| 权重 clip | 第500–1500步，非 FP 点收到 \|w\| ≤ 0.07 | 不适用 |
| 三轮开始 / 截止 | **13000,13500,14000 / 13499,13999,14499** | 不适用 |
| 三轮目标 / 实际提交 | 每行锁定16 / 18 / 19个余数组；第13499 / 13999 / 14499步提交，配对 gap 0.0094 / 0.0011 / 0.0005，最终 hard 95% | 不适用 |
| 收尾 | 第14499步起非 FP 全部在格点上，后501步只训 FP 和非量化参数 | 不适用 |
| Phase | 全模型共享，按 √E[g²]·(x−q)² 选择；刷新间隔250，第2000步冻结 | 同左 |
| FP 规则 | column % 20 == phase，其他目标坐标量化 | 同一 period-20 规则，按上述布局 |
| 目标矩阵内实际 FP 比例 | 5.00%（192个矩阵，1,474,560,000个目标参数） | 5.00% |
| 量化 | 4-bit，step=0.01，-0.07至0.07共15个值 | 相同 |
| 每次更新 tokens | 131,072 | 相同 |
| 验证间隔 | 100 | 100 |
| Best val loss / iteration | **2.948428 / 14300** | 2.9625 / 14300 |
| Final val loss / iteration | **2.9504 / 15000** | 2.9647 / 15000 |

## 验证集：每500步（5次验证）均值

| 步数窗口 | mid298_global | STE 15000 | 差（ours − STE） |
|---|---:|---:|---:|
| 100–500 | 3.4820 | **3.0243** | +0.4576 |
| 600–1000 | 3.3187 | **3.0270** | +0.2917 |
| 1100–1500 | 3.1376 | **3.0327** | +0.1049 |
| 1600–2000 | 3.0262 | **3.0235** | +0.0027 |
| 2100–2500 | **3.0147** | 3.0210 | −0.0063 |
| 2600–3000 | **3.0101** | 3.0187 | −0.0086 |
| 3100–3500 | **3.0049** | 3.0137 | −0.0088 |
| 3600–4000 | **3.0116** | 3.0201 | −0.0085 |
| 4100–4500 | **2.9994** | 3.0077 | −0.0083 |
| 4600–5000 | **3.0031** | 3.0120 | −0.0089 |
| 5100–5500 | **2.9923** | 3.0020 | −0.0098 |
| 5600–6000 | **3.0058** | 3.0159 | −0.0101 |
| 6100–6500 | **2.9872** | 2.9989 | −0.0117 |
| 6600–7000 | **2.9860** | 2.9997 | −0.0136 |
| 7100–7500 | **2.9916** | 3.0065 | −0.0149 |
| 7600–8000 | **2.9883** | 3.0031 | −0.0148 |
| 8100–8500 | **2.9938** | 3.0075 | −0.0138 |
| 8600–9000 | **2.9857** | 2.9978 | −0.0121 |
| 9100–9500 | **2.9804** | 2.9901 | −0.0097 |
| 9600–10000 | **2.9803** | 2.9886 | −0.0083 |
| 10100–10500 | **2.9854** | 2.9915 | −0.0061 |
| 10600–11000 | **2.9855** | 2.9901 | −0.0046 |
| 11100–11500 | **2.9809** | 2.9837 | −0.0028 |
| 11600–12000 | **2.9836** | 2.9844 | −0.0008 |
| 12100–12500 | **2.9764** | 2.9766 | −0.0002 |
| 12600–13000 | 2.9818 | **2.9797** | +0.0021 |
| 13100–13500 | 2.9880 | **2.9872** | +0.0007 |
| 13600–14000 | **2.9722** | 2.9843 | −0.0121 |
| 14100–14500 | **2.9631** | 2.9776 | −0.0146 |
| 14600–15000 | **2.9609** | 2.9755 | −0.0146 |

## 评估结果

| 数据集 | mid298_global | STE 15000 |
|---|---:|---:|
| WikiText 验证 | **3.2270** | 3.2425 |
| WikiText 测试 | **3.1948** | 3.2103 |
| CNN/DailyMail | **2.8847** | 2.9172 |
| arXiv | **3.4509** | 3.4720 |
| LAMBADA | **3.3537** | 3.3731 |
| PG19 | **3.2004** | 3.2338 |
| FineWeb 留出集 | **2.9071** | 2.9201 |
| 平均 | **3.1741** | 3.1956 |
