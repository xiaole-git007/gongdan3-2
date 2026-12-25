# 工单 03-2 · 水泵音频异常检测与跨工况泛化

在本机双击「启动检测.cmd」，浏览器会打开 http://127.0.0.1:8326/ 。运行时请保留服务进程。点击样本复听，切换 Mel、STFT 和 MFCC，点击波形定位。另两页显示 ROC、阈值扫描、噪声与分域性能。内置样本为有意选取的示例，整体性能看测试集。仅限本地演示和人工辅助复核。

## 数据与复现

项目复用工单 02 的 D04.json、D05.json 和按编号存放的单声道 WAV。位置见 configs/run.json，迁移时用 PUMP_DATA 指向含上述内容的 datasets 目录。原始 pump.zip、due.zip 及 WAV 不入 Git。使用工单 02 已编入索引的 4205 条 D04，不含压缩包中未入原索引的 8 条。D05 只用官方 source_test 和 target_test。检查每条 PCM 的 SHA-256，跨组无完全相同录音。数据按设备切分后才增强，详情见 outputs/split.csv。

运行环境为 Windows、Python 3.9.25、RTX 4060 Laptop、PyTorch 2.3.0+cu121，其余依赖见 requirements.txt。PowerShell 在本目录中执行以下命令。重新训练会覆盖模型与结果，建议在副本执行。服务演示无需再次训练。

~~~powershell
$py = "D:/jieshiqi/envs/yolo/python.exe"
& $py -m src.cache
& $py -m src.train
& $py -m src.evaluate
& $py -m src.analysis
& $py -m unittest discover -s tests -v
& $py launch.py
~~~

训练顺序固定为 AE、plain、delta、standard，seed 42，cuDNN deterministic，跨平台浮点和随机算子可能有偏差。训练日志见 outputs/training.txt。模型和阈值在 models/*.pt，当前名称在 selected.txt。Golden 清单固定在 tests/golden/cases.json，按 sample 字段指向工单 02 的 WAV，包含 16 条四类样本。回归容差为分数绝对差 0.001，标签不可变。错误预测也纳入回归，回归通过不等同于分类正确。验收测试输出见 outputs/test.txt。

## API

POST /api/detect 使用 multipart 字段 file，WAV 上限 32 MB，时长大于 0 且至多 120 秒，采样率 4–192 kHz，取第一通道。可选 snr 为 20、10、0 或 -5，用于人工高斯加噪，响应 synthetic_snr_db 非空时必须标记为合成。批量评估按全组随机序列生成噪声，单独调用的噪声实现可能与批量中某条不同。GET /api/detect/D04_03101 返回示例。GET /api/report 返回评估。GET /api/export/badcases 返回错误明细。/docs 有交互式接口说明。空文件 422 EMPTY_AUDIO，损坏或时长不符 422 INVALID_WAV_OR_LENGTH，超限 413，未知编号 404。上传录音不落盘。

sample_id 为录音编号，dataset_id 为 D04、D05 或 UPLOAD，task_type 为 audio_anomaly_detection，model_version 为 audio_v2.0。segments 含起止秒、分数与判别，display_segment 指向最高分片段，features 含时长、采样率、主频、波形和特征矩阵。inference_time_ms 包含解码与特征处理，不计网络传输。prediction.anomaly_score 是各段 sigmoid 分数最大值 p，p ≥ t 判为 abnormal。prediction.confidence 为相对阈值距离，异常侧 (p−t)/(1−t)，正常侧 (t−p)/t。它只描述决策间隔，不能解释成预测正确的概率。

详细结论与错误分析见 docs/评估报告.md，AI 工作记录和两次本地代码审查见 docs。
