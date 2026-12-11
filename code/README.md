# MI2LaTeX 源码模块说明

MI2LaTeX 把印刷数学公式图像转换成 LaTeX。训练时，数据准备脚本生成样本清单和词表，模型将图像编码为特征网格，再通过注意力和 LSTM 逐个生成 LaTeX token。训练脚本保存模型权重和预测，评测脚本计算分数，分析脚本用这些结果生成对比图表。

## 数据、模型与训练

| 模块 | 作用 |
| --- | --- |
| [`prepare_data.py`](prepare_data.py) | 读取已下载的 IM2LATEX-100K 图片归档、公式列表和官方划分，检查 SHA-256，匹配图像与标签。调用 `data.py` 预处理图片，输出训练、验证和测试的 JSONL 清单、词表、图片及数据统计。 |
| [`data.py`](data.py) | 实现公式图像的灰度化、笔迹裁剪、半尺度缩放和居中补白，并将图像转换为 PyTorch 张量。`FormulaDataset` 根据清单读取样本，`BucketBatchSampler` 按图像尺寸组批，`collate_batch` 为公式序列添加起止标记并补齐长度。 |
| [`model.py`](model.py) | 定义 MI2LaTeX 网络。CNN 提取局部图像特征，二维位置编码保留空间坐标，LSTM 解码器用加性注意力逐步读取图像并预测下一个 token。提供采样、贪心解码、束搜索和注意力轨迹。 |
| [`runner.py`](runner.py) | 训练与推理的主入口。`run` 负责 MLE 教师强制训练、基于句级 BLEU 奖励的 RL、选模、检查点保存和测试预测。`infer` 读取检查点识别单张图片。`score` 为已有预测重新计分，`preflight` 检查完整图像评测所需工具。 |

[数据协议](DATA.md)记录下载文件名、图像预处理规则、词表和数据划分。

## 评测、分析与验证

| 模块 | 作用 |
| --- | --- |
| [`metrics.py`](metrics.py) | 实现句级和语料级 BLEU，以及重渲染后的图像编辑相似度、严格匹配、去白列匹配和 IMEGE。管理公式渲染缓存，记录缺失预测、渲染失败和工具故障，并提供单个预测 JSONL 的评分入口。 |
| [`analyze.py`](analyze.py) | 读取训练历史与预测，绘制训练曲线、位置编码和注意力图。按参考公式长度分析识别表现，并按样本 ID 对齐外部基线或 Mathpix 预测，调用 `metrics.py` 评分。 |
| [`tools/evaluate_mle_test.py`](tools/evaluate_mle_test.py) | 直接加载 MLE 检查点，在测试集上执行束搜索，输出 `mle_predictions.jsonl` 和 `mle_text_scores.json`。用于只评估 MLE 阶段，也支持随机抽取部分测试样本。 |
| [`verify_model.py`](verify_model.py) | 检查 CNN 特征尺寸、二维位置编码、束搜索、梯度和历史权重兼容性。可选基准测试用于测量教师强制、束搜索或 RL 工作负载的耗时。 |
| [`verify_training.py`](verify_training.py) | 使用合成数据验证训练逻辑，包括 EOS 和 PAD 的损失计数、学习率调度、断点续训与连续训练的一致性，以及同一运行目录的写入锁。 |
| [`verify_metrics.py`](verify_metrics.py) | 使用合成公式和图像复核 BLEU、图像列编辑距离、渲染结果和失败处理。提供 BIDM 可执行文件时，还可验证 IMEGE 路径。 |
| [`tools/bidm-accelerate.patch`](tools/bidm-accelerate.patch) | 可选的 BIDM 上游 C 源码补丁。调整图像导数的存储布局并提前排除无法得到更小距离的候选，减少计算 IMEGE 的耗时。 |
| [`tools/BIDM-LICENSE.txt`](tools/BIDM-LICENSE.txt) | 保存 BIDM 上游项目的许可信息，供使用或分发相关工具时查阅。 |

[指标说明](METRICS.md)记录每项分数的计算规则、统计分母和外部渲染工具配置。

## 网页演示

| 模块 | 作用 |
| --- | --- |
| [`web_app.py`](web_app.py) | 启动本地 HTTP 服务并加载模型权重。提供 `/api/status` 查询状态、`/api/recognize` 本地识别、`/api/retry` 可选视觉模型复识别。负责上传校验、调用识别器和返回 LaTeX 及可用的公式预览。 |
| [`screenshot_inference.py`](screenshot_inference.py) | 处理实际截图中的大小、留白和分式结构差异。提供截图分析、墨迹重缩放、分式或宽间隔的切分、图像相似度和重复 token 检查，供网页识别器生成和筛选候选。 |
| [`vision_api.py`](vision_api.py) | 封装可选视觉模型接口。用户在网页中选择大模型复识别时，它向已配置的服务提交图片并整理返回的 LaTeX。默认本地识别使用 MI2LaTeX 权重。 |
| [`web/index.html`](web/index.html) | 定义网页结构，包括图片选择区、识别按钮、状态提示、LaTeX 结果框和公式预览区。 |
| [`web/app.js`](web/app.js) | 处理选图、拖放、粘贴、图片预览和复制结果，向本地后端发送识别请求并更新状态与结果。 |
| [`web/styles.css`](web/styles.css) | 定义页面布局、响应式样式、按钮状态和图像预览区的显示。 |

## 实验配置

`runner.py run --config` 读取下列 JSON，配置模型宽度、批大小、训练轮次、学习率、样本上限和解码参数。

| 配置 | 用途 |
| --- | --- |
| [`configs/smoke.json`](configs/smoke.json) | CPU 小规模联调，运行 4 轮 MLE 和 1 轮 RL，用于检查训练、推理和评分能否完整执行。 |
| [`configs/subset.json`](configs/subset.json) | CPU 子集实验，训练、验证和测试样本上限分别为 512、96、128，配置 23 轮 MLE 和 5 轮 RL。 |
| [`configs/full.json`](configs/full.json) | 全量复现配置，使用完整宽度的双向模型，配置 23 轮 MLE、学习率调度及 15 轮 RL。 |
| [`configs/overfit.json`](configs/overfit.json) | 小样本过拟合诊断，最多选 32 张训练图片，训练最多 200 轮，用于判断模型能否拟合少量样本。 |

## 按任务查找入口

| 任务 | 入口 |
| --- | --- |
| 直接运行课程交付版 | 打开 [复现 Notebook](../notebooks/MI2LaTeX论文复现.ipynb)，按 [仓库运行说明](../README.md) 安装依赖并运行全部单元。默认流程使用 Notebook 自带的样图、权重和评测记录。 |
| 从官方数据开始训练 | 先用 `prepare_data.py` 生成预处理数据，再用 `runner.py run` 读取对应配置。 |
| 用已有权重识别单张图 | 使用 `runner.py infer`，传入 `--image` 和 `--checkpoint`。 |
| 重新评估已保存的预测 | 双阶段结果使用 `runner.py score`，单个预测 JSONL 使用 `metrics.py`。 |
| 在浏览器演示 | 在 Notebook 中启用 `START_WEB`，或运行 `web_app.py --checkpoint` 并提供有效的权重文件。 |
