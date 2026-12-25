# P0 修订 · Codex 使用与核查记录

以下为本轮工作提示摘要与实测验证。旧版自审 1、2 保留为历史记录，对应 v2 提交，不代表当前数据。

|工作提示摘要|本轮改动|验证证据|
|---|---|---|
|消除前端和实验指标口径差异|固定分类阈值，按原始预测统一计算并单列复核|src.verify 从导出表独立重算 18 组指标，outputs/verification.csv|
|识别误报漏报并复现音频|按录音内容固定人工噪声，提供错误样本复听|回放 D04_03067，确认原始漏报、模型分歧转复核；人工 0 dB 提示重新采集|
|区分置信度与异常分数|按验证集同判定同分箱估计平滑正确率，复核时为空|test_confidence、test_multi、test_A06_strong|
|检验无信噪比标签的噪声拦截|最初未按带宽加权的方案漏拦大量 0 dB 样本，改为带宽加权后重测|test_unmarked_noise 使用另一随机种子上传 WAV，test_full_guard 检查整批结果|
|补充跨域证据|测试六个分组，已知 D05 转人工|test_six_domains、test_external_upload 及评估报告|

两次 P0 代码自审分别检查了噪声门控是否依赖已知 SNR，以及同一份 D05 原文件通过上传是否绕开复核。更改和测试见 Git 历史。未进行独立人工听诊或外部 PR 评审。

## 服务 3.1 补充记录

|提示摘要|工具与实现|可复核结果|
|---|---|---|
|核对阈值来源，保留全部候选|Codex、PyTorch 与 NumPy 重放 id_04|802 个候选，threshold_audit 通过|
|将自动归因与人工证据分离|Codex、SQLite 追加记录，批次隔离|ledger 与 unheard 在临时库通过，生产台账未填充|
|逐条核对目录和文件名语义|Codex、Python 测试核对三个 section|mapping 验证 1200 条 D05 录音|
|明确低可信拒识并给出公式|Codex、FastAPI 实测示例|formula、rejection、A06 通过|
