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
async function page(n) {
  $("desk").hidden = !!n;
  $("stats").hidden = !n;
  $("upload").style.display = n ? "none" : "flex";
  audio.pause();
  $("title").textContent = ["水泵音频异常检测", "模型评估", "噪声与跨工况"][n];
  $("sub").textContent = [
    "工单 03-2　 /　Log-Mel + CNN　 /　audio_v2.0",
    "D04　/　训练 id_00、02　/　验证 id_04　/　独立测试 id_06",
    "冻结 D04 权重与阈值　/　D05 不参与训练或选模",
  ][n];
  if (!n) return;
  report = report || (await fetchJSON("/api/report"));
  let c = report.comparison,
    z = Object.values(report.noise),
    s = $("stats");
  if (n === 1) {
    s.innerHTML =
      '<article><a href="/api/export/predictions">下载逐条预测 ↓</a><h2>同一测试集对比</h2>' +
      table({
        "卷积 AE · 工单 02": c.ae,
        "基础 CNN": c.plain,
        "去均值 CNN": c.delta,
        "增强 CNN · 当前": c.standard,
      }) +
      '<p class="note">增强模型检出 90 / 102 条异常。与工单 02 相比四项指标均提升。基础 CNN 的平均精度和 F1 更高，但漏掉 71 条异常。增强模型误报较多，建议人工复核。</p></article><article><h2>ROC 曲线　·　横轴误报率 / 纵轴召回率</h2>' +
      chart(
        {
          "增强 CNN": c.standard.roc,
          "基础 CNN": c.plain.roc,
          "卷积 AE": c.ae.roc,
        },
        [0, 0.25, 0.5, 0.75, 1],
      ) +
      '</article><article><a href="/api/export/badcases">下载错误明细 ↓</a><h2>阈值分析</h2><table><tr><th>阈值</th><th>误报率</th><th>漏报率</th><th>F1</th></tr>' +
      report.sweep
        .map(
          (r) =>
            "<tr><td>" +
            fixed(r.threshold) +
            "</td><td>" +
            pct(r.fpr) +
            "</td><td>" +
            pct(r.fnr) +
            "</td><td>" +
            fixed(r.f1) +
            "</td></tr>",
        )
        .join("") +
      "</table></article>";
  } else {
    s.innerHTML =
      "<article><h2>噪声鲁棒性　·　原音与人工高斯噪声</h2>" +
      chart(
        Object.fromEntries(
          [
            ["AUROC", "auc"],
            ["召回率", "recall"],
            ["F1", "f1"],
            ["误报率", "fpr"],
          ].map(([k, v]) => [k, z.map((r, i) => [i / 4, r[v]])]),
        ),
        ["原音", "20 dB", "10 dB", "0 dB", "−5 dB"],
      ) +
      '<p class="note">0 dB 与 −5 dB 下全部异常漏检。强噪声录音应重新采集，不能据此排除故障。</p>' +
      table(
        Object.fromEntries(
          z.map((v, i) => [["原音", "20 dB", "10 dB", "0 dB", "−5 dB"][i], v]),
        ),
      ) +
      "</article><article><h2>D05 跨工况测试</h2><p>目标域仅识别 30 / 300 条异常，泛化能力不足。source 为源域，target 为目标域，00–02 为工况分组。</p>" +
      table(report.domain) +
      "</article>";
  }
}
document.querySelectorAll("nav button").forEach(
  (b, i) =>
    (b.onclick = () => {
      document.querySelector(".on").classList.remove("on");
      b.classList.add("on");
      page(i);
    }),
);
