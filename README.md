服务 3.2 · guard-2。沿用 audio_v3.0 和验证阈值。无先前拒识原因时，融合分数在 [0.12,t) 且标准化分支至少 0.55，或融合分数在 [0.20,0.70)，均转人工。此规则参考已观察的 id_06 分布，同集回归未送审漏报由 12 降至 3，复核量由 415 增至 612。原始召回仍为 39.22%。D05 仍按外域复核，不主张泛化提升。

# 工单 03-2 · 水泵音频异常检测与跨工况泛化

在本机双击「启动检测.cmd」，浏览器会打开 http://127.0.0.1:8326/ 。运行时请保留服务进程。点击样本复听，切换 Mel、STFT 和 MFCC，点击波形定位。评估页与噪声页展示 ROC、阈值、质量拦截和分域表现。复核与验收页支持按错误编号试听。内置样本为有意选取的示例，整体性能看测试集。仅限本地演示和人工辅助复核。

## 数据与复现

项目复用工单 02 的 D04.json、D05.json 和按编号存放的单声道 WAV。位置见 configs/run.json，迁移时用 PUMP_DATA 指向含上述内容的 datasets 目录。原始 pump.zip、due.zip 及 WAV 不入 Git。使用工单 02 已编入索引的 4205 条 D04，不含压缩包中未入原索引的 8 条。D05 只用官方 source_test 和 target_test。检查每条 PCM 的 SHA-256，跨组无完全相同录音。数据按设备切分后才增强，详情见 outputs/split.csv。

运行环境为 Windows、Python 3.9.25、RTX 4060 Laptop、PyTorch 2.3.0+cu121，其余依赖见 requirements.txt。PowerShell 在本目录中执行以下命令。重新训练会覆盖模型与结果，建议在副本执行。服务演示无需再次训练。

~~~powershell
$py = "D:/jieshiqi/envs/yolo/python.exe"
& $py -m src.cache
& $py -m src.train
& $py -m src.evaluate
& $py -m src.analysis
& $py -m src.verify
& $py -m src.evidence
& $py -m src.checks
& $py launch.py
~~~

训练顺序固定为 AE、plain、delta、standard，再运行融合规则拟合。seed 42。P0 版复用已有权重，单独运行 python -m src.policy 即可重新选择验证集阈值和拟合分箱，无需重新训练卷积层。模型及阈值在 models 目录，跨硬件浮点运算可能有差异。训练日志 outputs/training.txt 对应原始四个网络，融合参数见 models/fusion.json。

## 接口与判定

POST /api/detect 使用 multipart 字段 file，WAV 上限 32 MB、120 秒，采样率 4–192 kHz，取第一通道。可选 snr 为 20、10、0、-5，按原始浮点 PCM 内容生成确定性高斯噪声。GET /api/detect/D04_03101?snr=0 返回合成示例，synthetic_snr_db 标明人工处理。GET /api/listen/D04_03101?snr=0 提供试听 WAV。GET /api/report 返回汇总。GET /api/errors?kind=FP&scenario=test 返回误报。GET /api/checks 返回测试用例。/docs 提供离线说明，/interactive 可交互调试。空文件 422 EMPTY_AUDIO，解码错误 422 INVALID_WAV_OR_LENGTH，超限 413，未知编号 404。上传录音不持久保存。

model_version 为 audio_v3.0。sample_id 为样本编号，dataset_id 为 D04、D05 或 UPLOAD。segments 给出时间、分数与复核原因。display_segment 为最高分段。features 包含采样率、时长和图形。inference_time_ms 包含特征处理与模型推理，不含网络耗时。
- prediction.anomaly_score 为最高段的 0.75 × 普通 CNN sigmoid + 0.25 × 标准化 CNN sigmoid。分数达到阈值时 raw_status 为 abnormal。
- confidence 按 D04 验证集的原始判定及宽度 0.2 的分数箱统计，取 (正确数+1)/(样本数+2)。confidence_support 为样本数。少于 20 条、需要复核或整条为多段时返回 null。它是描述性统计，验证集也用于选阈值，不能解释为单条正确概率。
- 最终使用 status。review 优先于 normal 和 abnormal。任一片段触发静音、过短、削波、强噪声、低可靠性、支持不足、多段汇总、已知 D05 或融合正常而旧增强报警时均需复核。没有标注的陌生设备无法仅凭文件名可靠识别工况。请勿将系统用于自动放行。

tests/golden/cases.json 保留原 16 个录音编号，按新版冻结分数、原始判定和最终处置，分数容差 0.001。WAV 留在本地 tests/golden，不入 Git。运行回归仍依赖原数据集。src.verify 独立从 CSV 重算 18 组指标。详见 docs/评估报告.md。


## 服务 3.1 复核流程

进入“复核与验收”，点击编号复听，填写复核人、归因、结论与依据，勾选复听确认后保存。每次修订追加到 local/reviews.sqlite3，时间按 UTC 保存，前端按本地时区显示。批次由 attribution.csv 的 SHA-256 标识，不同批次隔离。数据库不随 Git 发布。迁移前请备份 local 目录，当前批次可下载完整复核记录。仅本机自填，未验证签名。重新生成评估后请重启服务。

工程证据索引见 docs/工程记录.md。A06 检查两档强噪声均拒识，不以预测为正常或异常判通过。A10 在同环境重复两次，整个 prediction 绝对容差为零，不比较推理耗时。详细用例标准和运行日志分别为 outputs/cases.csv 与 outputs/test.txt。
