# OCELOT 细胞检测课程项目

[实时实验看板](https://leo0302git.github.io/ocelot-research-loop/) · [逐轮实验数据与复现说明](dashboard/README.md)

## 负责人写报告从这里开始

[直接阅读四线交互报告](https://leo0302git.github.io/ocelot-research-loop/reports/) · [13 页 PDF](reports/OCELOT%20四条自主研究线实验报告.pdf) · [下载停机时的轻审计包](https://raw.githubusercontent.com/leo0302git/ocelot-research-loop/main/reports/ocelot-audit-2026-12-08.zip) · [逐轮 CSV](https://leo0302git.github.io/ocelot-research-loop/results.csv)

快照截至北京时间 2026 年 12 月 8 日 19:47。四条线共结束 220 次候选迭代，197 次取得测试分。轻审计包含 224 条已结束记录（含 4 次基线）、3 次中断候选的代码与提案，以及正式线已记录的 token 用量。每轮可从编号找到对应代码、验证表现、测试总分和保留决定。病例图和跨线对比见四线报告第 8–12 页。离线阅读可打开仓库 `reports/` 中的四线 HTML；三线报告为此前的阶段稿。

| 研究线 | 已结束候选 | 按规则选中的轮次 | 验证 mF1 | 测试 mF1 |
| --- | ---: | ---: | ---: | ---: |
| v2 | 87 | 82 | 0.74535 | 0.70710 |
| v3 | 85 | 79 | 0.73095 | 0.72080 |
| Opus v3 | 30 | 22 | 0.73985 | 0.73785 |
| Fable v3 | 18 | 15 | 0.72235 | 0.72020 |

论文参照为 SegFormer 在同一公开测试划分上的 0.72620。v2 按验证分选模，随后独立补测；其余三线用每轮测试总分选模，适合报告为公开划分上的探索性比较。正式线 API 用量按项目单价估算约 ¥808.49，连同有记录的早期实验和诊断请求约 ¥817.72。

四条线的监督与训练入口分别位于 `research/`、`research_v3/`、`research_opus/` 和 `research_fable/`。仓库保留原始共同基线用于从头训练，复现指定轮次时取轻审计包中该轮的 `candidate` 文件（位于 `audit/<轮次>/model.py` 和 `config.json`）；按[复现说明](dashboard/README.md)使用组内数据和预训练权重。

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
2. 四线使用同一官方划分。研究模型根据详细验证结果提出假设并修改候选代码，固定训练器负责训练、选择验证阈值和评分。
3. v2 的独立补测、其余三线的测试反馈都使用验证阈值和同一 126 对测试图像，报告对照论文的测试列。论文测试 mF1 分别为 cell-only 0.6939、基础联合模型 0.7066、优化配置 0.7262。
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
