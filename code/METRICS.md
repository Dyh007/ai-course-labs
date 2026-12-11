# 评测协议

`runner.py score` 从已保存的两套预测重算。`metrics.py` 可以对单个预测 JSONL 运行。`analyze.py` 处理外部预测、长度分箱和 Mathpix，调用同一个 `evaluate_predictions`。

```bash
python runner.py score --run outputs/paper_bidir --output outputs/paper_bidir_rescore \
  --image-workers 8 --bidm /path/to/bidm
```

单文件评分命令使用 `--workers`。

```bash
python metrics.py outputs/paper_bidir/rl_predictions.jsonl \
  --output outputs/rl_rescore/metrics.json --details outputs/rl_rescore/details.jsonl \
  --cache-dir outputs/render_cache --workers 8 --bidm /path/to/bidm
```

## 五项指标与分母

| 指标 | 实现 |
|---|---|
| 语料 BLEU-4 | 按发布方规范化 token 汇总截断 n-gram 计数和长度惩罚，区分大小写，固定四阶，无平滑，0–100。只用存在合法规范化金标的行，缺预测视作空序列。 |
| 图像编辑相似度 | 二值图像转逐列比特串并做 Levenshtein。图高不同时顶部对齐。每对用两图最大宽度归一化，缺预测用金标宽度并记全部删除。总体分数为 100 × (1 − 距离总和 / 归一化列数总和)。图 4 类分箱使用逐图相似度的平均值。 |
| 严格图像完全匹配 | 二值化后尺寸和像素全部相同。 |
| 去白列图像完全匹配 | 去除图中全白列后，尺寸和像素全部相同。 |
| IMEGE | 将原始金标和预测渲染为 600 DPI 灰度 PGM，分别执行两方向 BIDM `35 31 -i 2`。率的调和平均为相似度，将误差百分比舍入到两位后以 100 减该误差。 |

独立预测清单保留每个官方测试 ID。规范化标签缺失只影响文本分母。有可用原始 LaTeX 并且能渲染的行进入图像分母。金标有效而预测缺失、空白或编译失败计 0 分。TeX 运行超时、渲染器故障或依赖故障单列，受影响的图像总体结果标为 `incomplete_tool_failure` 和 `null`。逐条错误、可用状态及得分都在 JSONL 中。多模型评测使用同一金标定义与渲染设置。

IMEGE 的 `imege_score` 用固定有效金标集合做分母。模型的无效预测记零。 `imege_score_measured` 仅计算 BIDM 成功对上的均值，并报告 `imege_measured_coverage` 和 `imege_valid_gold_samples`。BIDM 超时或工具故障使固定集合分数为 `null`，可从冻结预测重试。 `paired_metrics.json` 给出 MLE 和 RL 都完成 BIDM 的共同 ID 及条件均值。

训练 RL 的奖励另用句级 BLEU，取预测长度和 4 中较小的阶数，分值为 0–1。正式配置无平滑，smoke 配置用加一平滑验证梯度连通性。

## 渲染链与可比性

评测金标从原始 LaTeX 重渲染。使用 pdfLaTeX、12 pt article、`amsmath`、200 DPI Poppler 和非纯白像素外框裁剪。灰度不大于 128 视作黑色。IMEGE 另启用 `amssymb,amsfonts`，用相同栅格器渲染到 600 DPI。渲染固定第一页。每份报告包含栅格器与 TeX 版本、评分源码 SHA-256、预测 SHA-256，以及 BIDM 指纹。缓存按渲染器版本、模板和公式寻址。

`MI2LATEX_RASTERIZER=pdfium` 可显式选择 PDFium 做诊断，需安装 `pypdfium2==5.13.0`。本地验证用 PDFium 和 TeX Live 2026，服务器命令默认 Poppler。原 IMEGE 工具用 l2p、ImageMagick、Netpbm，栅格化切换可能产生数值差异。普通图像严格匹配、重渲染、宽度和总体聚合取法是用论文文字与现有基准约定实现的明确协议。论文未完整记录作者的渲染工具版本、失效项分母及聚合细节。 [im2markup 项目](https://github.com/harvardnlp/im2markup) · [IMEGE 参考代码](https://github.com/falvaro/imege/tree/8dce9c23fe96aa0e4ccd1bc015bf7ca291232a2b)

用本地栅格器与编译后的原版 BIDM 核验，`x^2+1` 与同式的 IMEGE 误差是 0.00%，与 `x2+1` 的误差是 26.03%。原 IMEGE 仓库的异式示例误差是 25.20%。 [本地核验](outputs/revision_probe/metrics_verification.json) · [原工具示例](https://github.com/falvaro/imege/tree/8dce9c23fe96aa0e4ccd1bc015bf7ca291232a2b#instructions)

## 构建论文所用的 BIDM

需 Git、make 和 GCC 或 Clang。提交固定为 `8dce9c23fe96aa0e4ccd1bc015bf7ca291232a2b`。 `-fgnu89-inline` 保留其旧式内联链接语义。

```bash
git clone https://github.com/falvaro/imege.git /tmp/mi2latex-imege
git -C /tmp/mi2latex-imege checkout 8dce9c23fe96aa0e4ccd1bc015bf7ca291232a2b
make -C /tmp/mi2latex-imege/BIDM 'FLAGS=-lm -Wno-unused-result -O3 -fgnu89-inline'
python runner.py preflight --bidm /tmp/mi2latex-imege/BIDM/bidm
python verify_metrics.py --bidm /tmp/mi2latex-imege/BIDM/bidm
```

`--bidm` 可用环境变量 `MI2LATEX_BIDM` 或 PATH 上的 `bidm` 替代。`--bidm-timeout` 设定单方向超时秒数，默认 150。工程保留基于同一提交的 [加速补丁](tools/bidm-accelerate.patch) 及其 [历史对拍](outputs/control/imege_bidm_validation.json)，可用于耗时的正式评分。

```bash
BIDM_ROOT=/tmp/mi2latex-imege
cp "$BIDM_ROOT/BIDM/bidm.c" "$BIDM_ROOT/BIDM/bidm_fast.c"
patch "$BIDM_ROOT/BIDM/bidm_fast.c" < tools/bidm-accelerate.patch
clang -fgnu89-inline -O3 -o "$BIDM_ROOT/BIDM/bidm_fast" \
  "$BIDM_ROOT/BIDM/bidm_fast.c" "$BIDM_ROOT/BIDM/pgmtextfea.c" \
  "$BIDM_ROOT/BIDM/libpgm.c" "$BIDM_ROOT/BIDM/libpbm.c" -lm
```

## 论文表 2 和 Mathpix 首 100 项

每条外部预测 JSONL 的 `id` 对齐测试清单，`prediction_tokens` 需要使用相同的规范化 token，`prediction` 是可渲染的 LaTeX。没有提供的 ID 以空预测计分，多余或重复 ID 会报错。

```json
{"id":"test:0:原图ID","prediction_tokens":["x","^","{","2","}"],"prediction":"x^{2}"}
```

```bash
python analyze.py --data data/paper --output outputs/paper_bidir \
  --scores-output outputs/paper_analysis --bidm /path/to/bidm \
  --baseline WYGIWYS /path/to/wygiwys.jsonl \
  --mathpix-predictions /path/to/mathpix.jsonl --mathpix-metadata /path/to/mathpix_meta.json
```

可重复传入 `--baseline`，名称可为 `INFTY`、`WYGIWYS`、`Double Attention` 或 `DenseNet`。生成 10 token 一个箱的长度曲线、有效样本数、失败率及截断率。输入同时含 WYGIWYS 时，图中才包含该对照。分析现有图像结果时将 `--scores-output` 指向已保存的评分目录。

Mathpix 对齐原始测试列表 `source_row` 0–99。元数据 JSON 至少含 `version` 和 ISO 格式的 `captured_at`，可添加 `normalization` 与 `semantic_annotation_protocol`。可在预测行附 `semantic_error` 与 `mi2latex_semantic_error` 两个布尔字段来保存同一人工规则的判定。分析报告保留版本、预测和权重指纹，输出 `left` / `right` 命令计数、人工标注交集和按图像得分差异挑选的案例。

表 2 原文值如下。工程需要外部系统的真实预测文件才能做本地重评。

| 论文方法 | BLEU | 图像编辑 | 完全匹配 | 去白列匹配 | IMEGE |
|---|---:|---:|---:|---:|---:|
| INFTY | 66.65 | 53.82 | 15.60 | 26.66 | |
| WYGIWYS | 87.73 | 87.60 | 77.46 | 79.88 | 90.26 |
| Double Attention | 88.42 | 88.57 | 79.81 | | |
| DenseNet | 88.25 | 91.57 | | | |
| MI2LaTeX MLE | 89.08 | 91.09 | 79.39 | 82.13 | 95.41 |
| MI2LaTeX MLE+RL | 90.28 | 92.28 | 82.33 | 84.79 | 96.15 |
