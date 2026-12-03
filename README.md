# 四分类滑窗 eTRCA 在线实验

从 `frequency_online` 独立整理的实验程序：一次训练、一次 eTRCA 测试。
训练与测试开始前分别等待空格，Esc 可提前退出。保留四目标连续闪烁、
cue 进度反馈、原始 EEG 保存和时序诊断。

## 运行

```powershell
cd D:\experiment\frequency_etrca_sliding
uv sync --locked
uv run python .\frequency_etrca_sliding.py --config .\frequency_config_120hz.json
```

500 ms 窗长、25 ms 步长：

```powershell
uv run python .\frequency_etrca_sliding.py --config .\frequency_config_120hz_500ms.json
```

也可直接覆盖参数，例如 500 ms 窗长、50 ms 步长：

```powershell
uv run python .\frequency_etrca_sliding.py --window-ms 500 --step-ms 50
```

实际显示器刷新率必须与配置一致。设备连接使用原项目的 USB8 SDK，
可用 `--device-name` 指定设备名。运行结果默认写入本目录的 `online_results/`。

## 实验设置

| 项目 | 默认值 |
|---|---|
| 四目标频率 | 9、10、11、12 Hz，初相位为 0 |
| 屏幕刷新率 | 120 Hz |
| EEG 采样率 | 2000 Hz |
| 窗长 / 步长 | 100 ms / 25 ms；均可配置 |
| 降采样 | 2 倍，处理后 1000 Hz |
| EEG 通道 | 零基索引 0、2、3、4、5、6 |
| 重参考 | 默认关闭；可用 `--enable-rereference` 开启 |
| 滤波 | 连续因果 50 Hz 陷波、单一 5–95 Hz 带通 |
| 训练 | 10 个 block，每个 block 四类各一次，共 40 次 |
| 每次训练 | 固定 5 s，前 1 s 不进入训练 |
| 测试 | 每类 8 次，共 32 次，每次独立均匀随机 3–5 s |
| 测试预热 | 0.5 s，沿用首个 target，正式试次计时在预热结束后开始 |
| 停止方式 | 最后一个测试 trial 完整结束；没有总秒数停止参数 |

测试在整个 32 次序列上随机分配，确保每类总数相同且相邻 target 不重复，
不采用每四次固定凑齐四类的排法。生成器按剩余数量加权选择可行目标，避免
最后剩下无法排列的同类；不保证所有合法完整序列等概率。序列和随机种子会保存。
默认每次测试使用新种子，`--test-seed 123` 可复现目标顺序和计划时长。
次数平衡不等于各类别累计时长相等。

训练 block 数可配置，但每次训练时长固定 5 s。训练完成后每个时间位置、
每个类别均须至少有 `min_samples=20` 个有效窗口才拟合；不足时明确终止并保存计数，
不会自动增加 block。较长窗口或严重掉帧可能需要用户增加训练 block 或调整参数。

## 时间位置模板

9/10/11/12 Hz 的联合刺激模式每 1 s 重复。25 ms 步长形成 40 个起点位置：
0、25、…、975 ms。每个位置训练一个四分类 eTRCA，包含四类平均模板和
四类 TRCA 空间滤波器组成的 ensemble 投影矩阵，总计 160 个类别模板。

以 500 ms 窗长为例，`[975,1475)`、`[1975,2475)` ms 都属于 975 ms 组。
周期边界处刺激和 EEG 不间断，所以使用完整连续窗口，无需拼接或拆分模板。
训练窗口必须全部位于同一有效注视段，不能跨 cue 切换、等待屏或刺激重启。
在线窗口允许跨 cue 切换；这种窗口会包含切换前后的信号。

训练和测试分别从刺激帧 0 开始；阶段内部 cue 切换不重置刺激帧。
测试预热与正式测试共享刺激时间基准。测试 target 标签只用于反馈与评分，
不参与窗口触发、模型选择、拟合或模型更新。

窗口起点绑定每 `step_frames` 帧的显示网格，模型索引为
`(start_frame % cycle_frames) // step_frames`。不用 rising edge，不做移位增强，
没有滤波子带或子带融合。完整窗口到齐后才分类，25 ms 是名义更新间隔，
不是物理端到端延迟。

参数校验要求窗长/步长对应整数原始采样点并兼容降采样；步长还须对应整数
显示帧并整除联合刺激周期。120 Hz 下 25、50、100 ms 均可用，20 ms 不可用。
500 ms / 25 ms 仍有 40 组；100 ms / 50 ms 有 20 组。
修改窗长、步长、频率或预处理后必须重新训练；每次启动都会重新训练。

采集沿用原项目的批量状态快照。首次观测到一个显示帧的原始采样点用于定位；
快照略过网格帧时，按名义帧间隔向前回推并对齐降采样网格。超过 50 ms 的
帧进度缺口、停滞或倒退会使相关窗口失效。`window_mapping_diagnostics.json`
记录回推及异常计数。名义步长可能受显示和批量采集抖动影响；软件时间戳
不能代替光电同步或 ADC 时间戳。

## 测试与复核

```powershell
uv run python -m unittest discover -v

# 缩短软件模拟：每类训练一次、测试一次；每次仍保持正式时长
uv run python .\frequency_etrca_sliding.py --simulate --headless --training-blocks 1 --min-samples 2 --test-trials-per-target 1 --test-seed 123 --output .\smoke_example
uv run python .\validate_sliding_run.py .\smoke_example
```

`--headless` 仅允许与 `--simulate` 一起使用，模拟新的空格输入。
验证器重建已消费的 EEG 窗口，核对训练索引、160 组位置/类别计数、模板平均、
空间滤波器广义特征方程、预测分数、标签隔离、测试平衡和反馈积分。
验证器会加载本实验保存的 joblib 模型，仅对可信的本地输出使用。

关键结果：`summary.json`、`config.json`、`time_slots.json`、`training.json`、
`frozen_model.joblib`、`predictions.json`、`recording.npz`、`frames.csv`、
`events.json`、`decoder_batches.csv`、`feedback_validation.json`。
运行验证器后增加 `sliding_validation.json`。

软件测试结果见 [TEST_RESULTS.md](TEST_RESULTS.md)。模拟结果检验流程与计算一致性，
不代表真人 EEG 分类准确率或实际屏幕/放大器时序。

## 文件结构

- `frequency_etrca_sliding.py`：运行入口。
- `online_experiment.py`：采集、解码进程、单训练/单测试调度、保存结果。
- `online_core.py`：参数校验、单带预处理、滑窗、时间位置模型及 eTRCA。
- `SSVEP_stimulator.py`：屏幕绘制与按键。
- `validate_sliding_run.py`：保存数据重放与独立核对。
- `feedback_progress.py`、`verify_feedback_run.py`：进度反馈及验证。
- `timing_diagnostics.py`、`pipeline_diagnostics.py`、`render_trace.py`：时序记录。
- `util.py`、`usb_acquisition_benchmark.py`：共享采集状态与 SDK 连接辅助。

新目录使用独立本地 Git 仓库。实验输出、模型、虚拟环境和模拟运行目录均不提交。
