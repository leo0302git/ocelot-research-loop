# Codex 研究闭环（第一版）

## v2 长跑（当前方案）

研究计划见 [PLAN_v2.md](PLAN_v2.md)。v2 使用独立的 `experiments/state_v2.json` 和 `experiments/runs/v2-run-*`，保留第一版结果。每个候选先训练 8 epoch，合格者从检查点继续到配置设定的总 epoch（基线为 30）；每四轮额外完整训练一次。研究 agent 可探索网络、组织上下文与辅助监督、增强、优化、损失和推理；固定训练器始终只用 train/val 选模型。

```bash
.venv/bin/python research/start_background.py --series v2
launchctl list | rg ai.ocelot.research.v2
tail -f experiments/runs/loop_v2.log
# 需要停止时：launchctl bootout gui/$(id -u)/ai.ocelot.research.v2
```

v2 最多运行 72 小时和 200 轮，验证 mF1 达到 0.75 或预算防线触发也会结束。独立的低优先级 CPU 进程 `research/test_watch.py` 会补测每轮已完成的模型，结果保存在 `experiments/interim_test_v2/run-XXXX/`，汇总见 `experiments/interim_test_v2/summary.csv`；8 epoch 筛选后未晋级的轮次标记为 `screen`。它不会向研究 agent 提供测试结果，模型选择仍只依据验证集。正常结束时，原循环还会将最佳模型的测试结果写入 `experiments/final_v2/`；电池供电且电量降至 5% 或连续运行错误时保留检查点、等待再次启动。与论文的 0.7262 应比较 test mF1；多轮查看 test 分数后，最终结果属于探索性比较。输入、输出、缓存读、缓存写分别按 3.6、18、0.36、4.5 元／百万 token 估算，费用记录仍可能漏掉超时请求。

流程是：先训练固定基线 → Codex 阅读验证结果并提出一个假设 → 修改小模型或配置 → 重新训练、用 OCELOT 评分器算 mF1 → 只保留更好的版本。每轮的假设、代码快照、训练日志、预测和评分都保存在 `experiments/runs/`；当前最佳代码保存在 `experiments/best/`，并恢复到 `research/candidate/`。中断后再次运行会从 `experiments/state.json` 继续。

## 运行

在 `cowork/` 目录执行：

训练依赖见 `research/requirements.txt`，另需安装 Codex CLI。虚拟环境只放在本项目的 `.venv/`。

```bash
# 数秒级联调，使用 8 张训练图、4 张验证图；分数不代表模型水平
.venv/bin/python research/loop.py --pilot --iterations 1

# 接通电源后长跑；总预算 1000 元，按每百万 token 36 元估算
caffeinate -i .venv/bin/python research/loop.py \
  --iterations 100 --hours 24 --budget-yuan 1000 --yuan-per-million 36 --target-score 0.73
```

需要退出时按 Ctrl-C。完整实验只使用官方 train/val，pilot 和完整实验的状态分别保存在 `state_pilot.json`、`state.json`。完整实验开始时会检查电源，每轮开始前再检查一次。单轮 Codex 默认最多 10 分钟，训练最多 2 小时。预算从所有已完成 agent 记录中的输入与输出 token 重新计算，包含 pilot；启动新一轮前预留 30 万 token 的费用。`--iterations 0` 可查看已有最佳状态和累计费用。

重新执行同一命令即可续跑。已完成的轮次不会重做；若停止时 agent 已提出改动，就从该改动继续训练；训练中断则从最近完成的 epoch 检查点继续；若评分已写出但总状态尚未更新，会复用评分结果。中断在一次 API 请求中间时，该请求可能没有完整用量记录。

本机后台运行可执行 `.venv/bin/python research/start_background.py`，它创建一次性 macOS `launchctl` 任务，结束后不会反复重启。用 `launchctl list | rg ai.ocelot.research` 查看运行状态，`tail -f experiments/runs/loop.log` 看进展，`launchctl bootout gui/$(id -u)/ai.ocelot.research` 停止。停下后再次执行启动命令即可续跑。

密钥从 `.secrets/apikey` 读取；`.secrets/baseurl` 可以是域名或完整 URL，域名会自动补成 `https://.../v1`。Codex 使用 Responses 接口。密钥、数据、模型权重和运行记录均不进入 Git。

## 证据与指标

- `agent.json`：假设、改动、预期效果和模型 token 用量。
- `candidate/`：该轮实际训练的代码快照；`before/`：上一最佳版本。
- `train.log`、`metrics.json`、`val_cases.json`：训练过程、逐类 F1、器官分组 F1、逐图结果。
- `pred_val.json`、`gt_val.json`：可直接交给 `ocelot23algo-ori/evaluation/eval.py` 复算的官方格式。
- `decision.json`：该轮是否提高了验证集 mF1；相同分数不替换最佳版本。

当前最佳小模型是 cell-only 热图 UNet。Codex 每轮可修改 `candidate/model.py` 和 `candidate/config.json`，尝试网络结构、训练超参数、预测阈值、组织上下文和损失函数。设置 `tissue_context: true` 后，训练器会把配准的组织图像裁成覆盖细胞视野两倍的上下文，与细胞 RGB 拼为六通道输入；模型需同时修改输入层。候选模型也可定义 `build_loss(config, device)` 替换默认加权 BCE。固定训练器保持相同的数据划分与官方评分方法。预训练和独立组织分割分支仍需扩展训练入口。0.73 是验证集的长跑停止条件；最终可比性需要单独看官方测试集，pilot 分数只用于联调。

v2、v3 和 v2 补测可使用电池运行，每 10 秒检查电量。电池供电且电量 ≤5% 时暂停；恢复训练从最近完整 epoch 的检查点继续。
