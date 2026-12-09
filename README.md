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

## TDCA 入口

`D:\experiment\frequency_tdca_sliding.py` 与本目录的同名入口使用这套共享框架，
只将算法切换为 TDCA。现有配置中的通道、滤波、降采样、窗口、训练和反馈设置均保留。
同一运行只测试所选的一种算法；原 eTRCA 入口和默认配置继续使用 eTRCA。

```powershell
cd D:\experiment\frequency_etrca_sliding
uv run python ..\frequency_tdca_sliding.py --config .\frequency_config_120hz.json
uv run python ..\frequency_tdca_sliding.py --config .\frequency_config_120hz_500ms.json
```

TDCA 默认参数为 `tdca_delays=5`、`tdca_harmonics=3`、`tdca_n_components=8`、
`tdca_regularization=1e-6`，可在 JSON 中设置，或用 `--tdca-delays`、
`--tdca-harmonics`、`--tdca-n-components`、`--tdca-regularization` 覆盖。
入口将配置的 `method` 覆盖为 `TDCA`，实际生效配置保存在结果目录的 `config.json`。
结果默认仍写入共享框架的 `online_results/`，可通过 `--output` 指定独立目录。

算法位于 `tdca.py`：每个时间槽联合训练四类，分别使用 9、10、11、12 Hz
对应的正余弦谐波参考投影。训练与预测都只使用当前窗口，移位后尾部补零；
5 点延迟在当前 1000 Hz 处理采样率下为 5 ms，包含原始副本共 6 组通道。
预测遍历四个候选投影，不使用在线提示标签选择投影。没有增加滤波器组或额外 EEG 样本。
这是基于 MetaBCI TDCA 与 `paired_decoder_1.py` 的一致零填充在线适配版。

软件验证：`uv run python -m unittest test_sliding_tdca test_sliding_etrca test_fit_runtime`。
录制回放验证：`uv run python validate_sliding_run.py <结果目录>`，支持两种算法。
比较参数时固定预处理与窗口设置，使用按试次或训练块划分的训练集内部验证；
在线测试只评估选定参数。模拟结果仅验证软件流程，不代表人体识别率或真实显示时序。

## GC 长帧对照

`Config` 与两份正式配置默认 `gc_policy="stimulus_paused"`，与 LDA 的默认策略一致。
保留 `default`、`precollect` 供定位和对照。只控制显示主进程，采集、解码和拟合进程保持原策略。

| 模式 | 操作 | 检验目的 |
|---|---|---|
| `default` | 保留原自动 GC，增加相同诊断 | 新版本基线，观察训练长帧能否复现 |
| `precollect` | 训练开始提示出现前完整回收一次，之后保留自动 GC | 初始化遗留的 GC 状态是否影响长帧触发 |
| `stimulus_paused` | 训练和测试提示出现前完整回收；提示等待及连续刺激期间暂停自动 GC | 消除刺激期间 GC 后长帧是否消失，以及内存增长是否可接受 |

`stimulus_paused` 在第一个 DRAIN 空白帧已提交后恢复原 GC 状态；模型安装后的
CATCHUP 阶段完成测试前回收，清空 `caught_since`，从下一次满足追赶条件开始重新累计
`catchup_hold_seconds`（默认 0.25 s）的连续就绪时间；不重置阶段超时、刺激帧或测试计时。
WARMUP 和 ONLINE 共用同一段暂停期，不在 cue 切换时回收。
退出顺序为清屏并交换、记录结束时间、恢复运行前 GC 开关，再停止进程和保存。
清屏失败仍恢复 GC，并在 `shutdown.json` 标明没有完成空白交换；外层保护独立恢复并保存 GC 策略。
frequency 的训练 block 固定，样本不足时终止，没有 LDA 的追加训练回退，因此不新增 `resume_training()`。
不改变 GC 阈值、刺激序列、窗口、拟合或评分规则。

需要复查 GC 因果关系时，保持同一窗口配置和测试种子，分别运行（实机空采，不添加 `--simulate`）：

```powershell
uv run python .\frequency_etrca_sliding.py --config .\frequency_config_120hz.json --gc-policy default --test-seed 123
uv run python .\frequency_etrca_sliding.py --config .\frequency_config_120hz.json --gc-policy precollect --test-seed 123
uv run python .\frequency_etrca_sliding.py --config .\frequency_config_120hz.json --gc-policy stimulus_paused --test-seed 123
```

500 ms 时将配置替换为 `frequency_config_120hz_500ms.json`。保留默认 10 个训练 block，
覆盖此前约 143–148 秒的异常位置；每种模式建议重复三次，交错运行顺序。

检查输出：

- `gc_policy.json`：实际模式、主动回收的阶段与耗时、GC 开关/计数/统计，以及每 5 秒一次
  的主进程工作集和私有内存（字节；不可用时为 null）。退出时写入，无逐帧磁盘操作。
- `gc_events.json`：回收代数、起止时间、逻辑阶段、已呈现阶段、最近交换时间、线程、开关及回收统计。
  `stage_at_start` 与 `presented_stage_at_start/stop` 可区分“状态机已切换”和“空白帧已提交”。
- `timing_diagnostics_summary.json`：保留全部长间隔，并用 `long_interval_count_by_scope` 分为
  同一刺激序列内的 `stimulus`、刺激进入/退出或序列变化的 `transition`、空白/等待期的 `non_stimulus`。
  WARMUP→ONLINE 若 `stimulus_id` 相同仍属 `stimulus`，与 LDA 使用相同口径；不只检查 GC 重叠项。
- `shutdown.json`：空白交换是否成功、结束时间依据及清理异常；headless 的结束不代表真实屏幕交换。
- `decoder_batches.csv` 和回放/反馈校验：检查采集、解码和结果一致性。

定位复测时先确认 `default` 能否复现，再对照另外两种模式。所有模式使用相同的新诊断记录，
旧版六次运行与新插桩模式不是严格配对实验。内存应比较相同时长、相似帧数下的增长；
保留帧日志本身就会占用内存，不能将所有增长都解释为循环垃圾。
模拟运行只验证控制流程，不能证明真实显示长帧已消失。

## 实验设置

拟合由独立的 `online-fitter` 进程完成。训练窗口按 `time_slot` 分块写入
`fit_input/`；DRAIN 完成后封存，解码进程继续读取原始数据并使用同一个
因果滤波器和窗口流。拟合进程保存并验证 `frozen_model.joblib` 后退出，
解码进程安装模型、追上采集，再显示测试开始提示。eTRCA 的权重、模板、
相关系数计算及实验协议保持不变，没有引入 LDA 的二级分类或 OOF。

`fit_threads=1` 限制拟合数值库线程；`fit_shutdown_seconds=5` 是退出时的
等待时间，超过后终止拟合进程。`fit_timeout_seconds=90` 覆盖请求拟合至
模型安装；`ring_seconds=120` 保留原值，但不再要求大于拟合超时。
`fit_lifecycle.json` 记录封存、拟合、保存、进程退出和模型安装时间。
`training.json` 的 `fit_seconds` 现在只记录算法拟合耗时，不包含保存。
训练映射在封存/拟合退出时关闭，临时文件在实验退出且相关进程停止后清理。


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

## 训练前等待休眠

`--waiting-sleep-ms` 默认 **0**：训练前等待画面继续绘制、交换缓冲和处理事件，
循环末尾不额外休眠，也不调用 `sleep(0)`。保留 `glfw.swap_interval(1)` 的垂直同步。
设置 `--waiting-sleep-ms 10` 可恢复原来的额外10 ms休眠进行对照；参数必须是有限非负数。
无窗口模拟没有垂直同步，参数为0时仍使用10 ms轮询休眠。

`run_options.json` 保存请求值与 `effective_waiting_sleep_ms` 实际值；
`summary.json` 保存 `waiting_sleep_ms` 和提示到空格接受的 `train_wait_seconds`。
开启时序诊断时，额外保存 `waiting_frame_timing.csv` 和 `waiting_timing_summary.json`，
记录 clear、swap、事件处理和休眠的主机时间戳，结束后写盘。
等待日志与刺激长帧统计分开。测试前等待、刺激序列、解码和拟合规则保持原流程。
