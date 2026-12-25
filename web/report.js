function table(items) {
  return (
    "<table><thead><tr>" +
    [
      "测试组",
      "样本",
      "AUROC",
      "AUPRC¹",
      "精确率",
      "召回率",
      "F1",
      "阈值",
      "TN",
      "TP",
      "误报",
      "漏报",
    ]
      .map((k) => "<th>" + k + "</th>")
      .join("") +
    "</tr></thead><tbody>" +
    Object.entries(items)
      .map(
        ([k, r]) =>
          "<tr>" +
          [
            k,
            r.n,
            fixed(r.auc),
            fixed(r.ap),
            pct(r.precision),
            pct(r.recall),
            fixed(r.f1),
            fixed(r.threshold),
            r.tn,
            r.tp,
            r.fp,
            r.fn,
          ]
            .map((x) => "<td>" + x + "</td>")
            .join("") +
          "</tr>",
      )
      .join("") +
    "</tbody></table><small>¹ AUPRC 使用平均精度 AP。误报、漏报单位为条。</small>"
  );
}
function chart(lines, ticks) {
  const colors = ["#5b4ee7", "#e65c47", "#079675", "#d59821"];
  return (
    '<svg viewBox="0 0 800 240">' +
    [0, 0.25, 0.5, 0.75, 1]
      .map(
        (t) =>
          '<path d="M55 ' +
          (202 - t * 180) +
          'h705" stroke="#e1e5ef"/><text fill="#727992" x="9" y="' +
          (207 - t * 180) +
          '">' +
          t +
          "</text>",
      )
      .join("") +
    ticks
      .map(
        (k, i) =>
          '<text x="' +
          (55 + (i * 705) / (ticks.length - 1)) +
          '" y="230" text-anchor="middle" fill="#727992">' +
          k +
          "</text>",
      )
      .join("") +
    Object.entries(lines)
      .map(
        ([k, line], i) =>
          '<polyline stroke-width="2.8" fill="none" stroke="' +
          colors[i] +
          '" points="' +
          line.map(([x, y]) => 55 + 705 * x + "," + (202 - 180 * y)).join(" ") +
          '"/>',
      )
      .join("") +
    '</svg><div class="center">' +
    Object.keys(lines)
      .map((k, i) => '<b style="color:' + colors[i] + '">● ' + k + "　　 </b>")
      .join("") +
    "</div>"
  );
}

const nav = [...document.querySelectorAll("nav button")];
function grid(head, rows) {
  return (
    "<table><tr>" +
    head.map((x) => "<th>" + x + "</th>").join("") +
    "</tr>" +
    rows
      .map(
        (row) =>
          "<tr>" + row.map((x) => "<td>" + x + "</td>").join("") + "</tr>",
      )
      .join("") +
    "</table>"
  );
}
const link = (file, title) =>
  '<a href="/api/export/' + file + '">' + title + " ↓</a>";
const noiseTitle = ["原音", "20 dB", "10 dB", "0 dB", "−5 dB"];
async function page(n) {
  nav.forEach((b, i) => b.classList.toggle("on", i === n));
  $("desk").hidden = !!n;
  $("stats").hidden = !n;
  $("upload").style.display = n ? "none" : "flex";
  audio.pause();
  $("reviewAudio")?.pause();
  $("title").textContent = [
    "水泵音频异常检测",
    "模型评估",
    "噪声与跨工况",
    "复核与验收",
  ][n];
  $("sub").textContent = [
    "工单 03-2　 /　双 CNN　 /　audio_v3.0",
    "D04　/　训练 00、02　/　验证 04　/　留出 06",
    "固定模型与阈值　/　D05 未参与训练",
    "按编号回放原始及人工加噪样本，核查测试记录",
  ][n];
  if (!n) return;
  report = report || (await fetchJSON("/api/report"));
  let s = $("stats"),
    c = report.comparison,
    z = Object.values(report.noise),
    f = c.fusion,
    t = report.domain.target;
  if (n === 1) {
    s.innerHTML =
      "<article>" +
      link("verification", "复算表") +
      '<h2>同一设备 · 原始二分类</h2><p class="note">融合模型命中 ' +
      f.tp +
      " / " +
      (f.tp + f.fn) +
      " 条异常。相比旧增强版，误报减少 " +
      (c.standard.fp - f.fp) +
      " 条，漏报增加 " +
      (f.fn - c.standard.fn) +
      " 条。下表包含转人工复核的录音。</p>" +
      table({
        "融合 CNN · 当前": f,
        "普通 CNN · 基线": c.plain,
        "卷积 AE · 工单 02": c.ae,
        "标准化 CNN · 旧版": c.standard,
        "去均值 CNN": c.delta,
      }) +
      "<p>仅在 id_04 验证集上按召回率 ≥ 60% 再最大化 F1，选出阈值 " +
      f.threshold.toFixed(6) +
      "（验证召回 " +
      pct(report.calibration.validation.recall) +
      "）。冻结后在 id_06 测试，实际召回为 " +
      pct(f.recall) +
      "，未达到验证集上的水平。</p>" +
      link("thresholds", "阈值候选") +
      link("validation", "验证集分数") +
      link("baselines", "基线明细") +
      link("predictions", "逐条预测") +
      "</article><article><h2>ROC 曲线 · 横轴误报率 / 纵轴召回率</h2>" +
      chart(
        {
          当前融合: f.roc,
          "普通 CNN": c.plain.roc,
          "卷积 AE": c.ae.roc,
          旧增强: c.standard.roc,
        },
        [0, 0.25, 0.5, 0.75, 1],
      ) +
      "</article><article><h2>原音阈值扫描</h2>" +
      grid(
        ["阈值", "误报率", "漏报率", "召回率", "F1"],
        report.sweep.map((r) => [
          fixed(r.threshold),
          pct(r.fpr),
          pct(r.fnr),
          pct(r.recall),
          fixed(r.f1),
        ]),
      ) +
      "</article>";
  } else if (n === 2) {
    s.innerHTML =
      "<article><h2>噪声鲁棒性 · 原始分类</h2>" +
      chart(
        Object.fromEntries(
          [
            ["AUROC", "auc"],
            ["召回率", "recall"],
            ["F1", "f1"],
            ["误报率", "fpr"],
          ].map(([k, v]) => [k, z.map((r, i) => [i / 4, r[v]])]),
        ),
        noiseTitle,
      ) +
      '<p class="note">这里的人工高斯加噪仅用于鲁棒性测试，不计入 D04 原音主指标。强噪声下几乎全部报警，召回率高也无法证明有效识别。</p>' +
      table(Object.fromEntries(z.map((v, i) => [noiseTitle[i], v]))) +
      "</article><article><h2>质量拦截与人工复核</h2>" +
      grid(
        [
          "条件",
          "盲测质量拦截",
          "总复核",
          "其中异常",
          "未复核漏报",
          "自动判定覆盖率",
        ],
        z.map((r, i) => [
          noiseTitle[i],
          r.blind_review,
          r.review,
          r.review_abnormal,
          r.released_fn,
          pct(r.accepted / r.n),
        ]),
      ) +
      '<p>盲测仅检查信号，不读取 SNR。总复核包括质量异常、低置信和模型分歧。0 dB、−5 dB 自动覆盖率均为 0%，全部拒识转人工，不能计作检测通过。</p></article><article><h2>D05 · 跨工况未通过</h2><p class="note">目标域误报 ' +
      t.fp +
      " / " +
      (t.fp + t.tn) +
      " 条正常录音，AUROC " +
      fixed(t.auc) +
      "。已知 D05 样本全部转人工，以下为拦截前预测。</p>" +
      table(report.domain) +
      "<p>00–02 为工况编号，source 为源域，target 为目标域。汇总行包含上方分组。未实施 D05 域适配。<a href='/docs#design' target='_blank'>工况映射、实验设计与下降原因 ↗</a></p></article>";
  } else {
    await reviewPage(s);
  }
}
nav.forEach((b, i) => (b.onclick = () => page(i)));
