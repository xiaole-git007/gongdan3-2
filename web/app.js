const $ = (id) => document.getElementById(id),
  audio = $("audio"),
  pct = (x) => (100 * x).toFixed(1) + "%",
  fixed = (x) => x.toFixed(3);
let data,
  view = 0,
  report,
  seq = 0,
  blob;
async function fetchJSON(url, opt) {
  const res = await fetch(url, opt);
  if (!res.ok) throw Error("请使用有效 WAV 文件，最长 120 秒、最大 32 MB。");
  return res.json();
}
function wave() {
  if (!data) return;
  const c = $("wave"),
    w = (c.width = 1600),
    h = (c.height = 230),
    g = c.getContext("2d"),
    v = data.features.wave;
  let max = Math.max(...v.flat().map(Math.abs), 0.00001),
    t = audio.currentTime - data.display_segment * 10;
  for (let i = 0; i < 800; i++) {
    g.fillStyle = i < t * 80 ? "#241f96" : "#7162ef";
    g.fillRect(
      i * 2,
      h / 2 - (v[i][1] * 104) / max,
      1.65,
      Math.max(1, ((v[i][1] - v[i][0]) * 104) / max),
    );
  }
}
function spec() {
  if (!data) return;
  const c = $("spec"),
    a = data.features[["mel", "stft", "mfcc"][view]],
    w = (c.width = a[0].length),
    h = (c.height = a.length),
    g = c.getContext("2d"),
    im = g.createImageData(w, h);
  const colors = [
    [15, 8, 48],
    [53, 32, 130],
    [119, 44, 164],
    [209, 68, 132],
    [251, 127, 68],
    [255, 245, 144],
  ];
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let f = a[h - 1 - y][x] / 51,
        k = Math.min(4, Math.floor(f)),
        i = (y * w + x) * 4;
      for (let j = 0; j < 3; j++)
        im.data[i + j] =
          colors[k][j] + (colors[k + 1][j] - colors[k][j]) * (f - k);
      im.data[i + 3] = 255;
    }
  g.putImageData(im, 0, 0);
  $("scale").innerHTML = [
    ["8 kHz", "1.77 kHz", "0 Hz"],
    ["8 kHz", "4 kHz", "0 Hz"],
    ["C20", "C10", "C1"],
  ][view]
    .map((x) => "<span>" + x + "</span>")
    .join("");
}
$("tabs")
  .querySelectorAll("button")
  .forEach(
    (b, i) =>
      (b.onclick = () => {
        document.querySelector(".active").classList.remove("active");
        b.classList.add("active");
        view = i;
        spec();
      }),
  );
$("play").onclick = () =>
  audio.paused
    ? audio
        .play()
        .catch(() => ($("alert").textContent = "浏览器无法播放该编码。"))
    : audio.pause();
audio.onplay = () => ($("play").textContent = "Ⅱ");
audio.onpause = () => ($("play").textContent = "▶");
audio.ontimeupdate = () => {
  if (data) {
    $("clock").textContent =
      audio.currentTime.toFixed(1) +
      " / " +
      data.features.duration_seconds.toFixed(1) +
      " s";
    wave();
  }
};
$("wave").onclick = (e) => {
  if (data)
    audio.currentTime = Math.min(
      data.features.duration_seconds,
      data.display_segment * 10 + (10 * e.offsetX) / e.target.clientWidth,
    );
};
const reasons = {
  domain: "跨工况未通过验证",
  noise: "强噪声，需重新采集",
  silent: "静音",
  short: "有效时长不足",
  clipped: "削波失真",
  low_confidence: "验证分箱可靠性低于 50%",
  insufficient_support: "验证参照少于 20 条",
  multi_segment: "多段录音需逐段核查",
  disagreement: "两模型判定不一致",
  weak_anomaly_review_band: "弱异常，核对原音",
  borderline_score_review_band: "分数落入人工复核区",
};
let lastId = "",
  labels = {};
$("snr").onchange = () => {
  if (lastId) run(lastId, null, $("snr").value);
};
function draw() {
  const p = data.prediction,
    f = data.features,
    bad = p.raw_status === "abnormal",
    review = p.status === "review",
    s = data.segments[data.display_segment];
  $("format").textContent =
    "16 kHz　·　单声道　·　" + f.duration_seconds.toFixed(2) + " s";
  $("filename").textContent = data.sample_id + ".wav";
  $("axis").innerHTML = [0, 2, 4, 6, 8, 10]
    .map((n) => "<span>" + (n + s.start) + " s</span>")
    .join("");
  $("offset").textContent =
    "分析片段 " +
    s.start +
    "–" +
    Number(s.end.toFixed(2)) +
    " s" +
    (s.end - s.start < 10 ? "（补零至 10 s）" : "") +
    "　·　主频 " +
    Math.round(f.peak_hz) +
    " Hz";
  let el = $("result");
  el.style.cssText =
    "--ink:" +
    (bad ? "#e7553c" : "#079675") +
    ";--tint:" +
    (bad ? "#fff1ed" : "#e9f9f3") +
    ";--p:" +
    pct(p.anomaly_score);
  if (review) el.style.cssText += ";--ink:#a96100;--tint:#fff4dc";
  el.innerHTML =
    '<div class="flex"><h2>检测结果</h2><span class="pill">' +
    (review ? "●　待复核" : bad ? "●　检出异常" : "●　未检出异常") +
    '</span></div><div class="ring"><div><b>' +
    fixed(p.anomaly_score) +
    '</b><small>异常分数</small></div></div><small class="center">判定阈值　' +
    fixed(p.threshold) +
    '</small><div class="detail">' +
    [
      ["原始判定", bad ? "异常" : "正常"],
      ["置信度 ⓘ", p.confidence == null ? "不适用" : pct(p.confidence)],
      ["推理耗时", data.inference_time_ms + " ms"],
      ["检测片段", data.segments.length + " 段"],
    ]
      .map(
        ([k, v]) =>
          '<div class="flex" title="根据 D04 验证集同判定同分箱估算，不代表单条录音的正确概率">' +
          k +
          "<b>" +
          v +
          "</b></div>",
      )
      .join("") +
    '</div><div class="note">' +
    (review
      ? p.review_reasons.map((k) => reasons[k]).join(" · ") +
        "。请人工复听，禁止自动放行。"
      : p.confidence == null
        ? "缺少适用的置信度统计，请人工复核。"
        : p.confidence < 0.5
          ? "该分箱历史正确率偏低，建议人工复核。"
          : bad
            ? "分数达到阈值，请复听并检查设备。"
            : "分数低于阈值，仍可能漏检弱异常。") +
    "</div><details><summary>分数与置信度如何计算</summary><p>异常分数取各段最高值，每段为 75% 基础 CNN 与 25% 标准化 CNN 的加权输出。置信度取验证集同判定同分箱的平滑正确率，当前箱 " +
    p.confidence_support +
    " 条。复核、多段或少于 20 条时不显示。</p></details>";
  if (data.segments.length > 1)
    el.innerHTML +=
      "<details><summary>查看各段分数</summary>" +
      data.segments
        .map(
          (r) =>
            r.start +
            "–" +
            r.end.toFixed(2) +
            " s　" +
            fixed(r.score) +
            (r.status === "review" ? " · 待复核" : ""),
        )
        .join("<br>") +
      "</details>";
  wave();
  spec();
  audio.ontimeupdate();
}
async function run(id, file, level = "") {
  const current = ++seq;
  audio.pause();
  $("alert").textContent = "正在检测…";
  try {
    let form = new FormData();
    if (file) form.append("file", file);
    const d = await fetchJSON(
      "/api/detect" + (file ? "" : "/" + id) + (level ? "?snr=" + level : ""),
      file ? { method: "POST", body: form } : undefined,
    );
    if (current !== seq) return;
    data = d;
    lastId = id;
    $("snr").disabled = !!file;
    $("snr").value = level;
    $("truth").textContent =
      labels[id] != null
        ? "标注 · " + (labels[id] ? "异常" : "正常")
        : "用户上传";
    if (blob) URL.revokeObjectURL(blob);
    audio.src = file
      ? (blob = URL.createObjectURL(file))
      : level
        ? "/api/listen/" + id + "?snr=" + level
        : "/api/audio/" + id;
    document
      .querySelectorAll("#samples button")
      .forEach((b) => b.classList.toggle("sel", b.dataset.uid === id));
    draw();
    $("alert").textContent = "";
  } catch (e) {
    if (current === seq)
      $("alert").textContent = e.message + " 下方保留上一次结果。";
  }
}
$("file").onchange = (e) => {
  if (e.target.files[0]) run("", e.target.files[0]);
  e.target.value = "";
};
async function init() {
  const a = await fetchJSON("/api/samples");
  $("state").textContent = "模型在线";
  a.forEach((r, i) => {
    let b = document.createElement("button");
    labels[r.id] = r.y;
    b.dataset.uid = r.id;
    b.innerHTML =
      '<svg viewBox="0 0 40 40"><rect width="40" height="40" rx="11" fill="' +
      (r.y ? "#ffefeb" : "#e0f7ef") +
      '"/><path stroke="' +
      (r.y ? "#ed694d" : "#09977b") +
      '" stroke-width="2.3" stroke-linecap="round" d="M10 18v4m5-9v14m5-18v22m5-16v10m5-8v6"/></svg><div><b>' +
      ["异常样本", "正常样本", "误报样本", "漏报样本"][i] +
      "</b><small>" +
      r.id +
      "</small></div>";
    b.onclick = () => run(r.id);
    $("samples").append(b);
  });
  await run(a[0].id);
}
init().catch(() => ($("state").textContent = "连接失败"));
