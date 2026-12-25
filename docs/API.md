服务 3.2 · guard-2。沿用 audio_v3.0 和验证阈值。无先前拒识原因时，融合分数在 [0.12,t) 且标准化分支至少 0.55，或融合分数在 [0.20,0.70)，均转人工。此规则参考已观察的 id_06 分布，同集回归未送审漏报由 12 降至 3，复核量由 415 增至 612。原始召回仍为 39.22%。D05 仍按外域复核，不主张泛化提升。

泵声质检 API 3.1 · 模型 audio_v3.0

一、输入与输出

POST /api/detect  接收 multipart/form-data，字段 file。WAV ≤ 32,000,000 字节，0 < 时长 ≤ 120 秒，采样率 4–192 kHz。取第一声道并转换到 16 kHz，10 秒不重叠切片，末段不足补零。GET /api/detect/{uid} 检测已收录录音。可选 snr ∈ {20,10,0,−5} 表示人工高斯加噪，省略为原音。GET /api/listen/{uid}?snr=0 试听合成结果。上传文件不持久保存。

二、异常分数与判定

aᵢ = sigmoid(普通 CNN 输出)，bᵢ = sigmoid(标准化 CNN 输出)
pᵢ = 0.75 × aᵢ + 0.25 × bᵢ
p = maxᵢ pᵢ，t = 0.3971659541130066
raw_status = abnormal 当且仅当 p ≥ t，否则为 normal。

segments 包含各段起止秒、plain、secondary、score。display_segment 为最高分段的零基索引，同分取最早段。prediction.anomaly_score 为 p，threshold 为 t。接口使用未舍入值，前端展示值不可代替原值。普通和标准化分支的独立实验阈值不用于截断融合输入。

三、置信度

k = min(4, floor(5p))，分箱键为原始二分类编号与 k 的组合，正常 0，异常 1。以 D04 设备 04 验证集同判定且同箱的 N 条录音为参照，C 为判对数。
confidence = (C + 1) / (N + 2)
confidence_support = N

复核、多段汇总或 N < 20 时，confidence 为 null，不是零。每段可单独查看。异常分数用于排序，置信度描述验证集同类判断的历史可靠性，不是单条正确概率，也不等于分数或阈值距离。验证集同时参与选模与选阈值，未做外部概率校准。例如 D04_03101 原音分数约 0.9991，落入 1_4 箱，N=38，C=25，置信度为 26/40 = 0.65。

四、系统处置

任一片段命中以下规则时，最终 status = review，禁止自动放行。保留 raw_status 和 review_reasons。无触发时 status = raw_status。
short 为有效长度 < 2 秒，silent 为 RMS < 0.00001，clipped 为幅度绝对值 ≥ 0.999 的占比 ≥ 1%。
noise 为已知人工 SNR ≤ 0 dB，或噪声底比值 ≥ 0.40。每通道先对 exp(Log-Mel) 取时间均值再除以相对带宽，比值为校正后功率的第 10 百分位与带宽加权均值之比。该值不是 dB。
disagreement 为 pᵢ < t 且 bᵢ ≥ 0.761128306388855。domain 为已知 D05 测试录音。未知设备不能靠此规则保证识别。

五、复核与审计

GET /api/errors?scenario=test&kind=FN&priority=true 返回优先排查的漏报。GET /api/reviews?case_id=test/D04_03068 返回该场景的自动证据、批次以及人工历史。POST /api/reviews 仅供真实复听后提交，字段为 case_id、batch、reviewer、category（人工归因）、decision、note、revision、listened。revision 为现有记录数，listened 必须为 true。人工结论支持确认标注、标注存疑、需现场排查、无法判断。写入成功为 201。修订只追加，不覆盖，也不更改原始标签和指标。GET /api/reviews.csv 导出当前批次记录，包含待复核行。复核人姓名为本机自填，无账号认证。

GET /api/report 获取实测指标，GET /api/checks 获取自动化结果。GET /api/export/thresholds 下载验证候选表。GET /openapi.json 为机器可读接口定义。
错误码包括 404 未知样本、409 复核版本冲突、413 上传超限、422 空文件、解码失败或字段错误。

六、拒识字段与统一响应

prediction.low_confidence 表示置信度低或无法可靠给出，prediction.manual_review 表示必须人工复核。本版保守策略下二者同时为 true，status=review，confidence=null。除前述质量规则外，分箱支持不足 20 条、估计正确率 < 0.50 或多段汇总也拒识。0.50 是新增的可靠性保护阈值，不改变异常分数和原始分类。单段正常可判时两个字段均为 false。先读 manual_review，不能把 null 当作 0 或把 raw_status 当作放行结论。

A08 空文件（上传零字节文件）返回 HTTP 422 和 {"detail":"EMPTY_AUDIO"}。
A09 损坏或不支持的 WAV、非法采样率和时长返回 HTTP 422 和 {"detail":"INVALID_WAV_OR_LENGTH"}。
超限 413 FILE_TOO_LARGE，非法噪声档位 422 INVALID_SNR。字段缺失执行 FastAPI 请求校验。

统一 JSON 示例见 outputs/example.json 与 /docs。示例由本机实测响应生成，仅省略波形与时频大数组。
