# OCELOT 细胞检测课程项目

[实时实验看板](https://leo0302git.github.io/ocelot-research-loop/) · [逐轮实验数据与复现说明](dashboard/README.md)

## 当前任务

输入是一对已配准的病理图像：高倍细胞图和覆盖更大范围的低倍组织图，另有描述二者位置关系的 metadata。模型输出细胞图中的多个 `(x, y, class, confidence)`；`class=1` 是非肿瘤细胞 BC，`class=2` 是肿瘤细胞 TC。组织分割标签可用于训练辅助任务，推理时只使用图像和 metadata。

官方评价逐类按置信度从高到低匹配预测点与真值点：同类、距离不超过 15 个原图像素且一对一匹配才算命中。先分别计算 BC 和 TC 的 F1，再取平均 mF1。主目标是细胞**定位和分类**，组织分割是可选的辅助监督。

## 工作区

| 路径 | 内容 |
| --- | --- |
| `proposal.pdf` | 已提交的 OCELOT 研究方案：细胞预训练、组织上下文、门控融合 |
| `data/ocelot2023_v1.0.1/` | 原始数据；train 400、val 137、test 126 对图像与标注 |
| `data/derived/` | 从原始 CSV 转换的验证集真值 JSON |
| `ocelot23algo-ori/` | 官方容器接口、评分逻辑与小型测试样例；本地 `evaluation/eval.py` 仅修复运行入口与 JSON 读取，原始 ZIP 留在本地 `archive/` |
| `references/` | OCELOT 上下文检测的 SegFormer 论文 |
| `experiments/` | Codex 提出假设、训练小模型、记录结果与下一轮修改的证据 |
| `bootstrap.md`、`docs/` | 早期 RARE 食管内镜选题的资料，属于另一任务，仅保留在本地 |

数据按 CC BY-NC 4.0 发布；论文和展示中引用 OCELOT 数据集论文。

## 实验约定

1. 先建立可复现的 cell-only 小模型和固定的预测后处理，再逐项测试组织信息、预训练与融合方法。proposal 是研究计划，方法选择可以由实验结果推动，但需记录改变的原因。
2. 所有迭代用同一 train/val 划分。Codex 根据验证集 mF1、逐类 F1 和错例提出下一轮假设；每轮只改少数因素，并把代码版本、配置、结果写进 `experiments/`。
3. test 集留到方案确定后用于最终报告。论文数字按相同数据划分、评分代码和后处理协议比较。作为量级参考，Sæther 等人报告 cell-only SegFormer 的 test mF1 为 0.6939，联合组织上下文的基础版本为 0.7066，再加样本筛选、细胞损失加权和测试时增强后为 0.7262。本项目以 0.7 左右作为可行的阶段目标。
4. 小模型承担实际推理；Codex 负责设计和分析实验，不进入最终模型的逐图推理流程。

## 本地评分

项目虚拟环境位于 `.venv/`，已安装 NumPy、Pillow 和 PyTorch。第一版 Codex 训练闭环的用法与运行记录说明见 [research/README.md](research/README.md)。

研究 agent 的 API 密钥和服务地址保存在本机 `.secrets/apikey`、`.secrets/baseurl`，已由 `.gitignore` 排除。2026-12-04 已用 `gpt-6.2-astra` 完成 Codex CLI 的 Responses 接口与命令工具调用测试。长期运行的实验记录只保存模型名、用量和结果，不写入密钥。

随包的 `user/inference.py` 只是演示输出格式的占位模型，`user/unet_example/` 也没有训练权重；`research/` 中已有独立的可复现实验入口。

```bash
.venv/bin/python ocelot23algo-ori/evaluation/eval.py \
  <prediction.json> data/derived/cell_gt_val.json
```

预测 JSON 使用官方 `Multiple points` 格式。每条点记录的 `name` 为按验证集文件名排序后的 `image_0`、`image_1` 等；`point` 为三个整数 `[x, y, class]`，`probability` 为 0 到 1 的浮点数。验证集真值 JSON 由官方 `convert_gt_csvs_to_json.py` 生成。原始评分脚本没有可运行的命令行入口，还重复读取同一个 JSON 文件；本地修复只影响文件读取与启动方式，匹配和计分逻辑保持原样。

## 参考

- [OCELOT 官方评分说明](https://ocelot2023.grand-challenge.org/evaluation-metric/)
- [SegFormer 组织上下文论文](https://www.ntnu.no/ojs/index.php/nikt/article/view/6223)
