# MI2LaTeX 公式图像识别

2026 年秋季人工智能课程大作业。实现数学公式图像到 LaTeX 的识别流程，包含模型训练、推理、评测和本地网页演示。

| 材料 | 入口 |
| --- | --- |
| 复现 Notebook | [MI2LaTeX 论文复现](notebooks/MI2LaTeX论文复现.ipynb) |
| Python 源码、实验配置与网页 | [源码模块说明](code/README.md) |
| 课程报告 | [Word 报告](docs/reports/) |
| 课程汇报 | [PPT](docs/slides/) |

## 从头运行 Notebook

下载或克隆仓库后，在含此 README 的目录打开终端，使用 Python 3.12 创建环境。

macOS 或 Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab
```

Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

从 JupyterLab 的文件栏打开 `notebooks/MI2LaTeX论文复现.ipynb`，选择 `Python 3` 内核，再选择「重启内核并运行全部」。若 GitHub 页面无法预览，请下载后在 JupyterLab 打开。

Notebook 内含样图、历史最佳 MLE 权重与冻结评测记录。默认流程使用 CPU 加载历史权重推理，并复算全量 MLE 与追加一轮 RL 的测试指标。第 6 节展示训练损失、配对测试结果和误差分析。安装依赖后即可离线运行，无需 API 密钥。运行产物写到 Notebook 所在目录下的 `MI2LaTeX_运行/`。

如需在浏览器使用公式识别，可将 Notebook 的 `START_WEB` 改为 `True`。可选的公式图片渲染需要 pdfLaTeX 和 Poppler。全量训练需另行下载 IM2LATEX-100K 数据，按 Notebook 的全量运行选项执行。[数据协议](code/DATA.md) · [指标说明](code/METRICS.md)
