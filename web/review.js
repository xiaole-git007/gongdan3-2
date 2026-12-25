const esc = (v) =>
  String(v ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
async function reviewPage(s) {
  const checks = await fetchJSON("/api/checks");
  s.innerHTML = `<article class="audit"><div class="flex"><h2>误报与漏报</h2><a href="/api/reviews.csv">导出全部复核记录 ↓</a></div>
 <div id="progress"></div><p class="note">先查未拦截漏报。自动归因只说明可观测的分数和特征差异，故障原因需结合现场记录确认。</p>
 <div class="filters"><select id="scene" aria-label="测试条件">${Object.keys(
   report.noise,
 )
   .map(
     (k, i) =>
       '<option value="' +
       k +
       '">' +
       (i ? "人工 " : "") +
       noiseTitle[i] +
       "</option>",
   )
   .join("")}${Object.keys(report.domain)
   .filter((k) => k.includes("/"))
   .map((k) => '<option value="' + k + '">D05 ' + k + "</option>")
   .join("")}</select>
 <select id="kind" aria-label="错误类型"><option value="FN">漏报</option><option value="FP">误报</option></select>
 <select id="human" aria-label="人工复核状态"><option value="all">全部状态</option><option value="todo">待人工复核</option><option value="done">已有记录</option></select><button id="urgent">仅看未拦截</button></div>
 <div id="errors"></div><div class="flex pager"><button id="prev">上一页</button><small id="count"></small><button id="next">下一页</button></div><div class="links">${link("attribution", "全量错误与归因")}${link("badcases", "原始错误明细")}<a href="/docs#design" target="_blank">D05 设计说明 ↗</a></div></article>
 <article><div class="flex"><h2>测试通过 ${checks.filter((r) => r.status === "PASS").length} / ${checks.length}</h2>${link("cases", "用例结果")}</div><p>通过代表程序满足对应断言，不代表跨域或强噪声识别合格。</p>
 <p class="note">A06 强噪声须低置信、拒识转人工，不能静默漏检。A10 同环境重复两次，预测字段完全相同，绝对容差 0，不比较耗时。</p>
 <div class="scroll">${grid(
   ["用例", "结果", "耗时 ms", "判定标准"],
   checks.map((r) => [r.case, r.status, r.ms, esc(r.criterion)]),
 )}</div><div class="links"><a href="/api/log">下载测试日志 ↓</a><a href="/docs#engineering" target="_blank">工程与 AI 记录 ↗</a></div></article>
 <dialog id="reviewDialog"><form id="reviewForm"><div class="flex"><h2 id="reviewTitle">人工复核</h2><button type="button" id="closeReview">关闭 ×</button></div><div id="facts"></div>
 <audio controls id="reviewAudio" preload="metadata"></audio><section id="oldNotes"></section>
 <label>复核人<input id="reviewer" required maxlength="60" placeholder="姓名或工号"></label>
 <label>归因分类<select id="cause"><option>暂不确定</option><option>环境噪声</option><option>标签存疑</option><option>设备差异</option><option>短时冲击</option><option>负载变化</option><option>弱异响</option><option>其他</option></select></label>
 <label>复核结论<select id="verdict" required><option value="">请选择</option><option>确认标注</option><option>标注存疑</option><option>需现场排查</option><option>无法判断</option></select></label>
 <label>复听记录<textarea required id="noteText" minlength="3" maxlength="1000" placeholder="记录异响时段、声音特征和判断依据"></textarea></label>
 <label class="confirm"><input type="checkbox" id="heard" required>我已复听并确认以上内容</label><p id="msg" role="status"></p>
 <button class="submit" id="saveReview">保存记录并自动记时</button></form></dialog>`;
  let index = 0,
    priority = false,
    token = 0,
    selected;
  const dialog = $("reviewDialog");
  dialog.onclose = () => $("reviewAudio")?.pause();
  $("closeReview").onclick = () => dialog.close();
  async function openCard(r) {
    selected = await fetchJSON(
      "/api/reviews?case_id=" + encodeURIComponent(r.case_id),
    );
    $("reviewForm").reset();
    $("msg").textContent = "";
    $("reviewTitle").textContent =
      r.sample + " · " + (r.error === "FN" ? "漏报" : "误报");
    let synth = r.scenario.startsWith("test") && r.scenario !== "test";
    $("facts").innerHTML =
      "<p>" +
      r.group +
      "　" +
      (synth ? "人工 " + r.scenario.slice(4) + " dB" : "原始录音") +
      "　标注 " +
      (+r.label ? "异常" : "正常") +
      " · 预测 " +
      (+r.pred ? "异常" : "正常") +
      '</p><div class="note"><b>自动分析 · ' +
      esc(r.cause) +
      "</b><br>" +
      esc(r.evidence) +
      "<br>与同场景同标签 " +
      r.peer_n +
      " 条中位数相比，对数能量差 " +
      r.energy_delta +
      "，时间波动差 " +
      r.spread_delta +
      "。</div>";
    $("reviewAudio").src = synth
      ? "/api/listen/" + r.sample + "?snr=" + r.scenario.slice(4)
      : "/api/audio/" + r.sample;
    $("oldNotes").innerHTML = selected.entries
      .map(
        (v) =>
          "<p><b>" +
          esc(v.reviewer) +
          " · " +
          esc(v.decision) +
          " · " +
          esc(v.category) +
          "</b><br>" +
          esc(v.note) +
          "<br><small>" +
          new Date(v.created_utc).toLocaleString() +
          " · 第 " +
          v.revision +
          " 次</small></p>",
      )
      .join("");
    dialog.showModal();
  }
  $("reviewForm").onsubmit = async (e) => {
    e.preventDefault();
    const payload = {
      case_id: selected.case.case_id,
      batch: selected.batch,
      revision: selected.entries.length,
      reviewer: $("reviewer").value.trim(),
      category: $("cause").value,
      decision: $("verdict").value,
      note: $("noteText").value.trim(),
      listened: $("heard").checked,
    };
    $("saveReview").disabled = true;
    try {
      const res = await fetch("/api/reviews", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        $("msg").textContent =
          res.status === 409
            ? "记录已更新，请重新打开核对。"
            : "请核对复核人及至少三个字的记录。";
        return;
      }
      dialog.close();
      await refresh();
    } catch {
      $("msg").textContent = "保存结果未知，请重新打开核对。";
    } finally {
      $("saveReview").disabled = false;
    }
  };
  async function refresh() {
    const ticket = ++token,
      key = $("scene").value,
      domain = key.includes("/");
    const q = new URLSearchParams({
      scenario: domain ? "external" : key,
      group: domain ? key : "",
      kind: $("kind").value,
      page: index,
      state: $("human").value,
      priority,
    });
    const d = await fetchJSON("/api/errors?" + q);
    if (ticket !== token || !$("errors")) return;
    if (index && !d.items.length) {
      index--;
      return refresh();
    }
    $("progress").innerHTML =
      "<div><b>" +
      d.cases +
      "</b>错误记录</div><div><b>" +
      d.completed +
      "</b>已有人工记录</div><div><b>" +
      d.urgent +
      "</b>原音未拦截待查</div>";
    $("count").textContent =
      d.total +
      " 条 · 第 " +
      (index + 1) +
      " / " +
      Math.max(1, Math.ceil(d.total / 8)) +
      " 页";
    $("errors").innerHTML = d.total
      ? grid(
          [
            "复听 / 填写",
            "归因分类",
            "人工复核记录",
            "标注 → 原判",
            "分数",
            "系统处置",
          ],
          d.items.map((r, i) => [
            '<button class="replay" data-i="' +
              i +
              '">' +
              r.sample +
              " ▶</button>",
            esc(r.category || r.cause) +
              "<small>" +
              (r.category ? "人工" : "自动分析") +
              "</small>",
            r.human
              ? esc(r.human) +
                "<small>" +
                esc(r.reviewer) +
                " · " +
                new Date(r.time).toLocaleString() +
                "</small>"
              : "待人工复核",
            +r.label ? "异常 → 正常" : "正常 → 异常",
            fixed(+r.score),
            r.status === "review" ? "拒识转人工" : "保留原判",
          ]),
        )
      : "<p>当前筛选下没有记录。</p>";
    document
      .querySelectorAll(".replay")
      .forEach((b) => (b.onclick = () => openCard(d.items[+b.dataset.i])));
    $("prev").disabled = !index;
    $("next").disabled = (index + 1) * 8 >= d.total;
    $("urgent").classList.toggle("active", priority);
  }
  $("prev").onclick = () => {
    index--;
    refresh();
  };
  $("next").onclick = () => {
    index++;
    refresh();
  };
  $("urgent").onclick = () => {
    priority = !priority;
    if (priority) {
      $("kind").value = "FN";
      $("scene").value = "test";
      $("human").value = "todo";
    }
    index = 0;
    refresh();
  };
  $("scene").onchange =
    $("kind").onchange =
    $("human").onchange =
      () => {
        index = 0;
        priority = false;
        refresh();
      };
  await refresh();
}
