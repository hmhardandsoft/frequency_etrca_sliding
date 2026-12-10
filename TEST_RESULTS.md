# 软件验证记录

## 2026-12-09：LDA realdata 滤波器与子带离线筛选

使用 `D:\experiment\12.8_realdata` 的四次完整真实录制，100 ms、500 ms各两次。
固定各自原窗长、边沿取窗节奏、六个EEG通道、2000 Hz原始采样、2倍降采样、
50 Hz/Q30陷波、关闭重参考及原 `in_sample` 融合训练方式。未改动正式在线配置。

完整报告：[REPORT.html](analysis_lda_filterbank_20261209/REPORT.html)。
全部候选：[screening_all.csv](analysis_lda_filterbank_20261209/screening_all.csv)；
逐次测试：[test_results.csv](analysis_lda_filterbank_20261209/test_results.csv)；
协议与脚本保存在同一分析目录，该目录按现有 `.gitignore` 保留在本地。

验证流程：

- 原始训练窗口逐个重建一致，基线窗口数据逐点一致；20,565个已发布预测全部复现，
  评分最大绝对误差约 `2.3e-11`，原时间准确率积分完全一致。
- 七种设计：Butterworth N=2/4/6，以及Hamming FIR 101/201/401/801 taps。
  七种均通过分块一致性和未来样本扰动的因果性检查。
- 每次录制10个训练block，按 `block % 5` 分五折，各候选使用相同划分；
  所有重叠窗口按完整block隔离。一级、融合LDA均仅使用该折训练数据拟合。
- 第一阶段比较原十子带和单子带；第二阶段比较入选滤波器的九组子带；
  再补查N=2 IIR和第一阶段最佳FIR在领先子带上的交互作用。
  每个窗长共30个不同候选，两种窗长共60个候选-窗长组合。
- 按训练CV锁定前两组后，才评估其在线测试段；沿用原日志发布时刻进行配对回放，
  不前移滤波输出、不补发原日志跳过窗口，不将离线耗时冒充真实发布延迟。

两次运行等权平均的完整时段测试结果：

| 固定窗长 | 原N=4十子带 | N=4三子带 | 相对原方案 | N=6三子带 |
|---|---:|---:|---:|---:|
| 100 ms | 86.58% | 87.08% | +0.50个百分点 | 86.53% |
| 500 ms | 83.51% | 83.59% | +0.09个百分点 | 83.13% |

三子带均为 `[[5,45],[12,45],[19,45]]` Hz。
N=6的训练CV最高，但在线测试完整时段未获益，切换恢复略慢。
N=4三子带四次测试均小幅提升，稳定段抖动减少，数值处理的滤波中位耗时约降低63%–64%。
500 ms的准确率收益很小；当前建议优先进行N=4三子带与原N=4十子带的实机配对复测，
不把两次重复视为已确立总体优势。FIR各候选没有形成替换IIR的依据；短FIR的实际低频
抑制与IIR明显不同，本结论针对本轮具体设计，不推广为滤波器家族的一般优劣。

本次数据为10 Hz LDA实验；frequency四频系统需要自己的真实数据复核。
离线回放不能重现改变反馈后对被试行为的影响；新方案真实积压、过期预测和显示时序
仍需实机测量。分析脚本未修改采集、刺激、实时解码代码。

复现（在本目录使用现有虚拟环境；Windows进程管道可能需要正常权限）：

```powershell
.\.venv\Scripts\python.exe .\analysis_lda_filterbank_20261209\screen.py --phase all --workers 4
.\.venv\Scripts\python.exe .\analysis_lda_filterbank_20261209\supplement.py
.\.venv\Scripts\python.exe .\analysis_lda_filterbank_20261209\report.py
```

## 2026-12-07：与 LDA 同步 GC 共通行为

`Config` 与两份正式配置默认改为 `stimulus_paused`，保留另外两种模式。
同步已呈现阶段及长间隔分类；退出先完成空白交换并记录结束时间，再恢复 GC、停止进程和保存。
清理步骤失败时继续处理其他步骤，外层独立恢复原 GC 开关并尝试保存策略记录。
frequency 没有追加训练回退，未引入 LDA 的 `resume_training()` 或追加训练逻辑。
CATCHUP 重新累计的是连续追赶就绪时间，不重置阶段超时、刺激帧或正式测试计时。

完整回归 `python -m unittest discover -q`：**56 项全部通过**。
新增 6 项测试覆盖默认配置、关闭探针时的呈现边界、长间隔分类及汇总、CATCHUP 就绪保持、
外层异常恢复，以及显示主循环中的清屏/进程等待/诊断解绑/日志保存故障注入。
Windows 沙箱下旧反馈测试的 `tempfile.TemporaryDirectory()` 出现访问拒绝；
经工具权限流程在沙箱外执行同一套测试后全部通过，没有修改该旧测试以绕过校验。

使用两份正式 JSON（保留当前 `test_warmup_seconds=0`），只覆盖为 1 个训练 block、
每类 1 次测试、`min_samples=2`、测试种子 123，未用命令行覆盖 GC 策略：

| 输出目录 | 窗长 | 训练窗口 | 重放预测 / 独立分数核对 | 反馈审计 |
|---|---:|---:|---:|---|
| `smoke_gc_sync_100` | 100 ms | 626 | 648 / 648 | 通过 |
| `smoke_gc_sync_500` | 500 ms | 563 | 632 / 632 | 通过 |

两次均完整结束，四类各完成 1 次；`validate_sliding_run.py` 与 `verify_feedback_run.py`
全部通过。主动完整回收分别发生于 waiting、catchup；已呈现 TRAIN/WARMUP/ONLINE 期间
GC 事件为 0。DRAIN 后恢复、测试前暂停、结束后恢复的检查点符合预期，退出无清理错误，
临时训练目录已清理。headless 记录明确为 `ended_at_basis="headless"`，不声称完成真实屏幕交换。

复现命令（输出目录需尚不存在）：

```powershell
python -m unittest discover -q
python frequency_etrca_sliding.py --config frequency_config_120hz.json --simulate --headless --training-blocks 1 --min-samples 2 --test-trials-per-target 1 --test-seed 123 --output smoke_gc_sync_100
python frequency_etrca_sliding.py --config frequency_config_120hz_500ms.json --simulate --headless --training-blocks 1 --min-samples 2 --test-trials-per-target 1 --test-seed 123 --output smoke_gc_sync_500
python validate_sliding_run.py smoke_gc_sync_100
python validate_sliding_run.py smoke_gc_sync_500
python verify_feedback_run.py smoke_gc_sync_100
python verify_feedback_run.py smoke_gc_sync_500
```

下一步实机验证：

1. 120 Hz 下分别运行 100 ms、500 ms 的正式完整配置，固定测试种子，各重复至少两次。
   使用默认 `stimulus_paused`，检查 `stimulus` 长间隔及 GC 重叠、采集/解码积压和主进程内存趋势，
   同时检查 `transition`，尤其最后一帧刺激到空白交换的间隔；空白期长间隔单独报告。
2. 分别在训练中、拟合中、测试中按 Esc，确认先清屏，进程正常退出，`gc_policy.json` 的原开关恢复，
   `shutdown.json` 记录成功交换且无清理错误；中途退出的 `completed=false` 属预期。
3. 对完整运行再执行重放及反馈校验。如出现新的刺激长帧，再用相同配置的 `default/precollect`
   配对定位；无需把三模式对照作为每次正式实验的必经步骤。

模拟只验证软件流程和结果一致性，真实刷新间隔及放大器连续性仍需上述实机检查。

## 2026-12-06：GC 长帧定位开关

新增 `default`、`precollect`、`stimulus_paused` 三种主进程对照模式，默认保持自动 GC。
49 项完整回归通过，随后新增的真实主循环异常恢复专项也通过（当前共 50 项测试）。
GC 专项覆盖不改变默认策略、主动回收次数、刺激阶段禁止主动回收、恢复原开关、
Windows 主进程内存采样、事件阶段归属，以及 spawn 子进程仍开启自动 GC。
异常专项在暂停 GC 后注入主循环错误，确认退出恢复与临时训练文件清理。

`smoke_gc_paused` 使用 500 ms、一个训练 block、每类一次测试：完整模拟流程通过；
563 个训练窗口、651 次预测通过回放与独立分数核对，反馈审计通过。
两次主动回收分别在 waiting 和 catchup，TRAIN/WARMUP/ONLINE 没有记录 GC，退出开关恢复。

```powershell
python frequency_etrca_sliding.py --config frequency_config_120hz_500ms.json --gc-policy stimulus_paused --simulate --headless --training-blocks 1 --min-samples 2 --test-trials-per-target 1 --test-seed 123 --output smoke_gc_paused
python validate_sliding_run.py smoke_gc_paused
python verify_feedback_run.py smoke_gc_paused
```

以上验证控制流程，不证明真实显示长帧已消除。实机需按 README 的三种模式运行完整
10-block 对照，比较刺激阶段长帧、GC 事件、内存增长及采集/解码连续性。

## 2026-12-06：独立进程拟合

最终代码执行 `python -m unittest discover -q`：**44 项全部通过**。
Windows 沙箱中原有 `tempfile` 测试遇到目录权限错误，完整测试改在沙箱外执行后通过；
新增进程测试在沙箱内也通过。错误任务 ID 和取消测试会有预期的子进程异常输出。

新增验证覆盖：

- 100 ms / 25 ms 步长和 500 ms / 50 ms 步长的独立进程拟合，训练索引、
  计数、模板、预测标签与直接拟合一致，分数容差 `rtol=atol=1e-10`。
- 人为阻塞拟合时，真实解码子进程继续消费数据；父进程确认拟合进程退出前不安装模型。
- 拒绝错误任务 ID、损坏模型和错误训练快照；等待阶段取消、拟合中取消、强制终止及超时门控。
- 子进程停止后关闭映射并清理临时文件。

端到端模拟使用 6 通道、40 槽、单训练 block、每类一次测试、`min_samples=2`，
不是默认 10-block 完整负载。运行命令（输出目录不能预先存在）：

```powershell
python frequency_etrca_sliding.py --config frequency_config_120hz.json --simulate --headless --training-blocks 1 --min-samples 2 --test-trials-per-target 1 --test-seed 123 --output smoke_fit_100ms
python frequency_etrca_sliding.py --config frequency_config_120hz_500ms.json --simulate --headless --training-blocks 1 --min-samples 2 --test-trials-per-target 1 --test-seed 123 --output smoke_fit_500ms
python validate_sliding_run.py smoke_fit_100ms
python validate_sliding_run.py smoke_fit_500ms
python verify_feedback_run.py smoke_fit_100ms
python verify_feedback_run.py smoke_fit_500ms
```

两次完整流程及两个审计程序均通过：

| 窗长 | 训练窗口 | 回放及独立分数检查 | 封存耗时 | 纯拟合耗时 | 封存后至安装期间解码批数 / 最大批末积压 |
|---|---:|---:|---:|---:|---:|
| 100 ms | 626 | 651 | 4.07 ms | 12.66 ms | 90 / 0 样本 |
| 500 ms | 563 | 652 | 8.79 ms | 20.53 ms | 79 / 10 样本（5 ms） |

这是单次软件模拟的记录，不是最坏时延保证。两次均在拟合进程退出后安装模型，
之后才出现测试就绪提示；最终临时训练目录均已清理。

另用 `fit_timeout_seconds=0.000001`、`fit_shutdown_seconds=0.05`、2 秒环形缓冲区
运行 `smoke_fit_timeout`：按预期以返回码 1 结束，没有安装模型或进入测试，临时文件清理通过。

下一步依次验证：默认 10-block 的 100/500 ms 软件完整负载；真实放大器与显示器完整协议；
检查 `fit_lifecycle.json`、`decoder_batches.csv`、帧时序及预测发布延迟；
最后测试实际设备断开和拟合/保存期间人工退出。真实显示时序和被试识别准确率尚未验证。

## 历史验证

验证日期：2026-12-03（用户时区 America/Los_Angeles）。

## 自动化测试

在新目录独立虚拟环境中执行：

```powershell
uv sync --locked --offline
uv run --locked --offline python -m unittest discover -v
uv run --locked --offline python frequency_etrca_sliding.py --help
```

40 项测试全部通过，命令行入口及显示模块导入通过。包含：

- 100/500 ms 窗长的 40 组周期索引、跨周期窗口、完整窗口到齐后才输出。
- 120/600 Hz 配置、可调步长约束、批量快照略过网格帧的处理及异常间隔。
- 分批大小不改变窗口或特征；刺激重启、训练跳过段、cue 边界、无效原始采样点。
- 移除在线标签、cue 段编号及刺激亮度信息后，窗口路由与 EEG 特征保持一致。
- 单带因果处理与全数据独立滤波计算一致；重参考开关均有覆盖。
- eTRCA 模板均值、跨试次协方差、空间滤波器广义特征方程和独立相关性分数。
- 400 个计数/随机种子组合的全局平衡、不相邻重复、非固定四试次 block 排列。
- 10 个训练 block、固定 5 s、随机 3–5 s、最后一个 trial 完成后才结束。
- 测试空格等待、采集就绪判断、等待画面绘制、冻结后不再训练。
- 反馈积分、保存结果反馈审计、时序诊断及切换后 1 s 排除指标。

## 多进程模拟及保存数据复核

| 运行目录 | 窗长 / 步长 | 训练 block | 测试每类次数 | 时间位置组数 | 有效训练窗口 | 最少每组每类样本 | 重放核对预测 | 结果 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `smoke_100ms` | 100 / 25 ms | 1 | 1 | 40 | 626 | 3 | 651 | 通过 |
| `smoke_full_500ms` | 500 / 25 ms | 10 | 8 | 40 | 5626 | 30 | 4945 | 通过 |
| `smoke_500ms_step50` | 500 / 50 ms | 1 | 1 | 20 | 281 | 3 | 330 | 通过 |

完整规模运行确实完成 40 次训练、32 次测试，测试完成计数为 `[8,8,8,8]`。
短模拟只减少训练 block 和测试次数，并降低最少训练样本数至 2；每个训练 trial
仍固定 5 s，每个测试 trial 仍随机 3–5 s。

前两次模拟在隔离构建目录使用原项目已安装的 Python 环境运行，随后保存至本项目；
第三次在新项目独立虚拟环境中运行。最终完整单元测试也在新项目独立环境中通过。

每次运行均使用 `validate_sliding_run.py` 对保存数据进行复核：训练索引、有效窗口计数、
模板平均、空间滤波器、因果滤波、全部分类分数、在线标签隔离、试次计划与实际顺序、
结束条件及反馈积分均通过。`validation_results.json` 保存三个运行的验证摘要。
原始模拟数据保留于对应 `smoke_*` 目录，由 `.gitignore` 排除，不进入提交。

复现完整规模模拟：

```powershell
uv run python .\frequency_etrca_sliding.py --config .\frequency_config_120hz_500ms.json --simulate --headless --test-seed 123 --output .\smoke_reproduce_full
uv run python .\validate_sliding_run.py .\smoke_reproduce_full
```

模拟按键用于验证流程，未进行真实放大器采集、实际屏幕按键操作或光电同步测量。
模拟分类准确率不作为真人 EEG 性能结论。
