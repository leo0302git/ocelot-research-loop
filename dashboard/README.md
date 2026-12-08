# OCELOT 实验看板

[打开看板](https://leo0302git.github.io/ocelot-research-loop/) · [逐轮 CSV](https://leo0302git.github.io/ocelot-research-loop/results.csv) · [发布分支](https://github.com/leo0302git/ocelot-research-loop/tree/gh-pages)

v2 根据验证结果保留模型，独立进程使用验证阈值在 126 张测试图像上补测。v3、Opus v3 和 Fable v3 每轮接收验证集分析和单一测试 mF1，以测试分数决定保留哪个模型。模型的预期效果由当轮 agent 提出，实测效果见分数。仅初筛轮次训练 8 个 epoch。第 0 轮是各线基线。Opus v3 和 Fable v3 分别由 Claude Opus 和 Claude Fable 提出改动，并独立训练各自的基线。顶部卡片显示最新轮次、最近完成的 epoch 和可展开的本轮改动。记录以监督程序确认完成为准。v3 早期因沙箱故障原样重复基线的三次运行已归档，不计为有效迭代。

## 队员复现一轮

在单独的项目检出中进入仓库根目录，将组内相同版本的数据放到 `data/ocelot2023_v1.0.1/`，核对训练、验证、测试分别有 400、137、126 对图像。使用 Python 3.11 创建本地环境。

```sh
python3.11 -m venv .venv
.venv/bin/pip install -r research/requirements.txt
```

下面复现 v3 第 2 轮。用看板上的轮次编号替换后缀即可。对 v2，训练入口与候选目录都换成 research，测试入口用 research/final_eval.py（额外传 --output-dir）。仅初筛模型训练时加 --stage screen --epochs-override 8。使用 MUSE 的轮次还需要按 research/pretrained/README.md 准备预训练权重。

```sh
run=v3-run-0002
out=experiments/replay/$run
mkdir -p "$out/candidate"
for file in config.json model.py; do
  git fetch origin gh-pages
  git show "origin/gh-pages:audit/$run/$file" > "$out/candidate/$file"
  cp "$out/candidate/$file" "research_v3/candidate/$file"
done
.venv/bin/python research_v3/experiment.py --run-dir "$out"
.venv/bin/python research_v3/score_test.py --run-dir "$out"
```

重训单个模型使用已保存的候选代码，无需模型 API。训练设备、依赖版本和随机算子可能影响末位分数。完整自动迭代的启动方式见 research/README.md 、research_v3/PLAN.md 和 research_fable/PLAN.md。

## 同步

在持有实验记录的 Mac 上运行 `bash dashboard/publish.sh`。脚本在仓库的 .publish 目录维护独立的 gh-pages 检出，导出完成轮次和当前训练阶段。Pages 的发布源为 gh-pages 分支根目录。浏览器每两分钟检查新快照。导出的 record.json 包含验证集明细、训练曲线、决策和可用的 API 用量。测试结果仅含总体 mF1。实验权重和数据集在本地保存。

本机登录会话中运行 `python3 dashboard/schedule.py` 即可每 10 分钟独立同步一次。已加载时 launchctl 会拒绝重复启动。重新登录后可以再次运行。同步日志位于仓库根目录的 .publish/pages.log 和 .publish/pages.err。
