# 软件验证记录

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
