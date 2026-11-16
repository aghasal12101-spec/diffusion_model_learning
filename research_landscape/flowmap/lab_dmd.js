// 分布匹配蒸馏（DMD）分支 · 交互实验
// 学生分布用一组粒子表示（相当于"网络足够灵活"的理想生成器）。每一步：对每个粒子 x 采样重加噪时间 t 和噪声 ε，
// 得到 x_t = (1−t)x + tε，然后按 x ← x + η·E[ x̂_real(x_t) − x̂_fake(x_t) ] 移动。
// x̂ 是去噪后的干净样本估计（Tweedie），两者之差与 score 之差 s_real − s_fake 只差一个正的系数 t²/(1−t)，
// 这正是 DMD / DMD2 代码里的更新方向。老师（real）用解析的高斯混合后验；fake 用当前粒子（带小带宽 h）的高斯混合后验。
(function () {
  "use strict";
  const FL = window.FlowLab; if (!FL || !FL.ui) return;
  const { rng, MODELS, EX, sampleData, Plot, Chart, shell, canvas, slider, seg, legend, el, fmt, css, alpha } = FL.ui;
  const M = MODELS.six, S2 = M.S * M.S, H2 = 0.15 * 0.15, N = 160;
  const d2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;

  // 高斯混合 Σ_k N(c_k, s2 I) 在 z_t = (1−t)x + tε 下的后验均值 E[x | z_t]
  function emix(C, s2, z, t) {
    const st2 = (1 - t) * (1 - t) * s2 + t * t, g = (1 - t) * s2 / st2;
    let mx = -Infinity; const lp = new Float64Array(C.length);
    for (let k = 0; k < C.length; k++) { const dx = z[0] - (1 - t) * C[k][0], dy = z[1] - (1 - t) * C[k][1]; lp[k] = -0.5 * (dx * dx + dy * dy) / st2; if (lp[k] > mx) mx = lp[k]; }
    let s = 0, ex = 0, ey = 0;
    for (let k = 0; k < C.length; k++) { const p = Math.exp(lp[k] - mx); s += p; ex += p * (C[k][0] + g * (z[0] - (1 - t) * C[k][0])); ey += p * (C[k][1] + g * (z[1] - (1 - t) * C[k][1])); }
    return [ex / s, ey / s];
  }
  const realAll = (z, t) => emix(M.mus, S2, z, t);
  const CLS = [M.mus[0], M.mus[1]];             // 条件 c 对应的两个模式（CFG 实验用）
  const realCond = (z, t) => emix(CLS, S2, z, t);
  const TR = { full: [0.02, 0.98], low: [0.02, 0.3], high: [0.5, 0.98] };

  // 一步 DMD 式更新。o: {real(z,t), fake: 粒子数组或 null（null 表示没有 fake，只用老师）, extra(x,t,z) 附加项, tr, K, eta, ca}
  function dmdStep(X, o, R) {
    const V = new Array(X.length);
    for (let i = 0; i < X.length; i++) {
      const x = X[i]; let gx = 0, gy = 0;
      for (let k = 0; k < o.K; k++) {
        const t = o.tr[0] + (o.tr[1] - o.tr[0]) * R.u(), z = [(1 - t) * x[0] + t * R.n(), (1 - t) * x[1] + t * R.n()];
        const g = o.dir(x, z, t); gx += g[0]; gy += g[1];
      }
      V[i] = [gx / o.K, gy / o.K];
      if (o.add) { const a = o.add(x); V[i][0] += a[0]; V[i][1] += a[1]; }
    }
    return { X: X.map((x, i) => [x[0] + o.eta * V[i][0], x[1] + o.eta * V[i][1]]), V };
  }

  /* ---------------- 度量 ---------------- */
  function energy(X, Y) {
    let xy = 0, xx = 0, yy = 0;
    for (const x of X) for (const y of Y) xy += Math.sqrt(d2(x, y));
    for (let i = 0; i < X.length; i++) for (let j = i + 1; j < X.length; j++) xx += Math.sqrt(d2(X[i], X[j]));
    for (let i = 0; i < Y.length; i++) for (let j = i + 1; j < Y.length; j++) yy += Math.sqrt(d2(Y[i], Y[j]));
    return Math.max(0, 2 * xy / (X.length * Y.length) - 2 * xx / (X.length * (X.length - 1)) - 2 * yy / (Y.length * (Y.length - 1)));
  }
  function modeCounts(X) {
    const cnt = M.mus.map(() => 0);
    X.forEach(x => { let b = 0, bd = Infinity; M.mus.forEach((m, k) => { const d = d2(x, m); if (d < bd) { bd = d; b = k; } }); if (Math.sqrt(bd) < 0.6) cnt[b]++; });
    return cnt;
  }
  const covered = cnt => cnt.filter(c => c >= 0.25 * N / M.mus.length).length;
  const offManifold = X => X.filter(x => Math.min(...M.mus.map(m => Math.sqrt(d2(x, m)))) > 0.6).length;
  const meanRadius = X => X.reduce((s, x) => s + Math.hypot(x[0], x[1]), 0) / X.length;
  // 老师的"一步去噪"：DMD 用老师权重初始化生成器，相当于把纯噪声直接送进去噪器，输出挤在均值附近
  const teacherInit = (R, real) => Array.from({ length: N }, () => (real || realAll)([R.n(), R.n()], 0.9));
  const sideInit = R => Array.from({ length: N }, () => [M.mus[0][0] + 0.12 * R.n(), M.mus[0][1] + 0.12 * R.n()]);

  /* ---------------- 通用：粒子面板 + 播放控制 ---------------- */
  function drawCloud(P, Y, X, V, opt) {
    opt = opt || {};
    P.clear();
    if (opt.bg) opt.bg(P);
    Y.forEach(y => P.dot(y, 1.6, alpha(css(opt.dataColor || "muted"), opt.dataAlpha || 0.45)));
    X.forEach((x, i) => {
      if (V && i % 5 === 0) { const v = V[i], L = Math.hypot(v[0], v[1]), sc = L > 1.2 ? 1.2 / L : 1; if (L > 1e-3) P.arrow(x, [x[0] + 0.7 * sc * v[0], x[1] + 0.7 * sc * v[1]], alpha(css("term-b"), 0.8), 1.1); }
      P.dot(x, 2.3, css("term-a"));
    });
    P.frame();
  }
  function player(S, maxStep, stepFn, drawFn, resetFn) {
    const btns = el("div", "lab-btns");
    const bRun = el("button", "lab-btn", "开始"), bStep = el("button", "lab-btn", "走一步"), bReset = el("button", "lab-btn", "重置");
    [bRun, bStep, bReset].forEach(b => { b.type = "button"; btns.appendChild(b); });
    let timer = null, step = 0;
    const api = {
      el: btns, get step() { return step; },
      stop() { clearTimeout(timer); timer = null; bRun.textContent = "开始"; },
      reset() { api.stop(); step = 0; resetFn(); drawFn(); }
    };
    function run() {
      if (timer) return; bRun.textContent = "暂停";
      const loop = () => { for (let k = 0; k < 2; k++) { stepFn(); step++; } drawFn(); if (step >= maxStep) { api.stop(); return; } timer = setTimeout(loop, 30); };
      loop();
    }
    bRun.addEventListener("click", () => timer ? api.stop() : run());
    bStep.addEventListener("click", () => { api.stop(); stepFn(); step++; drawFn(); });
    bReset.addEventListener("click", api.reset);
    return api;
  }
  const num = (k, v, cls) => `<div class="lab-num"><span>${k}</span><b class="mono ${cls || ""}">${v}</b></div>`;

  /* ======================================================
     实验 1：两个 score 之差推动样本（DMD 的基本机制）
     ====================================================== */
  function labDMD(fig) {
    const S = shell(fig, "实验 · 用 x̂_real − x̂_fake 推动生成样本");
    const P = Plot(canvas(S.plots, 520, 520, "数据分布与生成样本（粒子）"), 520, 520, 3.6);
    const hc = el("div", "lab-hist"); S.plots.appendChild(hc);
    const H = Chart(canvas(hc, 560, 160, "能量距离随步数变化"), 560, 160, { x0: 0, x1: 200, y0: 0.001, y1: 10, logy: true, xticks: [0, 50, 100, 150, 200], yticks: [0.001, 0.01, 0.1, 1, 10], xlabel: "步数", ylabel: "能量距离" });
    const sFake = seg([["none", "没有 fake：只用老师"], ["dmd", "DMD：老师 − fake"]], fig.dataset.fake || "dmd");
    const sInit = seg([["teacher", "老师一步去噪（挤在原点）"], ["side", "全部挤在一个模式上"]], fig.dataset.init || "teacher");
    const sTr = seg([["full", "全程 t∈[0.02, 0.98]"], ["low", "只用低噪声 t ≤ 0.3"], ["high", "只用高噪声 t ≥ 0.5"]], fig.dataset.trange || "full");
    const sEta = slider("步长 η", 0.05, 0.6, 0.05, 0.3);
    S.ctl.append(el("span", "lab-ctl-name", "更新方向"), sFake.el, el("span", "lab-ctl-name", "初始生成分布"), sInit.el, el("span", "lab-ctl-name", "重加噪时间 t 的范围"), sTr.el, sEta.el);
    const Y = sampleData(M, rng(7), N);
    let X = [], V = null, hist = [], R = rng(3);
    const dir = (x, z, t) => { const er = realAll(z, t), ef = sFake.v === "none" ? x : emix(X, H2, z, t); return [er[0] - ef[0], er[1] - ef[1]]; };
    function reset() { R = rng(3); X = sInit.v === "side" ? sideInit(rng(5)) : teacherInit(rng(5)); V = null; hist = [[0, energy(X, Y)]]; }
    function stepFn() { const r = dmdStep(X, { dir, tr: TR[sTr.v], K: 4, eta: sEta.v }, R); X = r.X; V = r.V; const s = pl.step + 1; if (s % 2 === 0) hist.push([s, energy(X, Y)]); }
    function draw() {
      drawCloud(P, Y, X, V);
      H.draw([{ pts: hist.map(([s, e]) => [Math.min(s, 200), Math.min(Math.max(e, 0.001), 10)]), color: "term-a" }]);
      const cnt = modeCounts(X);
      S.read.innerHTML = num("步数", pl.step) + num("能量距离（越小越接近数据）", fmt(hist[hist.length - 1][1], 3), "ta") +
        num("覆盖到的模式", covered(cnt) + " / 6") + num("各模式的粒子数", cnt.join(" · ")) +
        `<p class="lab-note">${fig.dataset.note || "粒子相当于「网络足够灵活时」的生成样本；老师 score 是精确的，fake score 用当前粒子精确计算。真实训练里两个 score 都只是近似。"}</p>`;
    }
    const pl = player(S, 200, stepFn, draw, reset);
    S.ctl.append(pl.el, legend([["muted", "数据样本"], ["term-a", "生成样本（粒子）"], ["term-b", "更新方向", "line"]]));
    [sFake, sInit, sTr].forEach(s => s.on(() => pl.reset()));
    pl.reset();
    return { redraw: draw };
  }

  /* ======================================================
     实验 2：fake score 跟不上（DMD2 的 TTUR）
     ====================================================== */
  function labTTUR(fig) {
    const S = shell(fig, "实验 · fake score 每步更新几次");
    const twin = el("div", "lab-twin"); S.plots.appendChild(twin);
    const counts = (fig.dataset.compare || "1,5").split(",").map(Number);
    const panels = counts.map(n => {
      const box = el("div", "lab-panel"); twin.appendChild(box);
      box.appendChild(el("span", "lab-sub", `每步更新 fake ${n} 次`));
      return { n, P: Plot(canvas(box, 360, 360, `fake 更新 ${n} 次的粒子图`), 360, 360, 3.6), X: [], F: [], V: null, hist: [] };
    });
    const hc = el("div", "lab-hist"); S.plots.appendChild(hc);
    const H = Chart(canvas(hc, 560, 170, "生成样本平均半径随步数变化"), 560, 170, { x0: 0, x1: 160, y0: 0, y1: 4, xticks: [0, 40, 80, 120, 160], yticks: [0, 1, 2, 3, 4], xlabel: "生成器更新步数", ylabel: "平均半径" });
    const sRho = slider("fake 每次更新的学习率 ρ", 0.005, 0.2, 0.005, 0.02, v => v.toFixed(3));
    const sEta = slider("生成器步长 η", 0.1, 0.8, 0.05, 0.5);
    S.ctl.append(sRho.el, sEta.el);
    const Y = sampleData(M, rng(7), N);
    let R = rng(3);
    function reset() {
      R = rng(3); const X0 = teacherInit(rng(5)), F0 = sampleData(M, rng(11), N); // fake 网络从老师初始化：一开始它描述的是数据分布
      panels.forEach(p => { p.X = X0.map(x => x.slice()); p.F = F0.map(f => f.slice()); p.V = null; p.hist = [[0, meanRadius(p.X)]]; });
    }
    function stepFn() {
      const rho = sRho.v;
      panels.forEach(p => {
        for (let u = 0; u < p.n; u++) p.F = p.F.map((f, i) => [f[0] + rho * (p.X[i][0] - f[0]), f[1] + rho * (p.X[i][1] - f[1])]);
        const F = p.F, r = dmdStep(p.X, { dir: (x, z, t) => { const er = realAll(z, t), ef = emix(F, H2, z, t); return [er[0] - ef[0], er[1] - ef[1]]; }, tr: TR.full, K: 4, eta: sEta.v }, R);
        p.X = r.X; p.V = r.V; p.hist.push([pl.step + 1, meanRadius(p.X)]);
      });
    }
    function draw() {
      panels.forEach(p => drawCloud(p.P, Y, p.X, p.V));
      const target = [[0, 2.2], [160, 2.2]];
      H.draw([{ pts: target, color: "muted", dash: [2, 4] }].concat(panels.map((p, i) => ({ pts: p.hist.filter((_, k) => k % 2 === 0).map(([s, v]) => [Math.min(s, 160), Math.min(v, 4)]), color: i ? "term-b" : "term-a", dash: i ? [4, 3] : null }))));
      S.read.innerHTML = num("生成器步数", pl.step) + panels.map((p, i) => {
        const cnt = modeCounts(p.X);
        return num(`fake ${p.n} 次 · 平均半径（数据为 2.2）`, fmt(meanRadius(p.X), 2), i ? "tb" : "ta") + num(`fake ${p.n} 次 · 能量距离 / 各模式粒子数`, fmt(energy(p.X, Y), 3) + " / " + cnt.join("·"));
      }).join("") + `<p class="lab-note">fake 网络从老师初始化，之后按 F ← F + ρ(X − F) 追赶当前生成分布，每次生成器更新前追赶 n 次。追得慢时，排斥项用的是「过时」的生成分布，样本会冲过头再拉回，平均半径来回摆动，类似 DMD2 附录里像素亮度的振荡。</p>`;
    }
    const pl = player(S, 160, stepFn, draw, reset);
    S.ctl.append(pl.el, legend([["muted", "数据样本"], ["term-a", "生成样本"], ["term-b", "更新方向", "line"]]));
    sRho.inp.addEventListener("change", () => pl.reset());
    pl.reset();
    return { redraw: draw };
  }

  /* ======================================================
     实验 3：CFG 增强（CA）与分布匹配（DM）
     ====================================================== */
  function labCFG(fig) {
    const S = shell(fig, "实验 · 把 DMD 梯度拆成 CA 和 DM");
    const P = Plot(canvas(S.plots, 520, 520, "条件 c 的两个模式与生成样本"), 520, 520, 3.6);
    const hc = el("div", "lab-hist"); S.plots.appendChild(hc);
    const H = Chart(canvas(hc, 560, 160, "平均半径随步数变化"), 560, 160, { x0: 0, x1: 200, y0: 0, y1: 8, xticks: [0, 50, 100, 150, 200], yticks: [0, 2, 4, 6, 8], xlabel: "步数", ylabel: "平均半径" });
    const sMode = seg([["ca", "只用 CA"], ["dm", "只用 DM"], ["both", "CA + DM（实际的 DMD）"]], fig.dataset.mode || "both");
    const sA = slider("CFG 强度 α", 1, 5, 0.25, 3);
    S.ctl.append(el("span", "lab-ctl-name", "生成器的更新方向"), sMode.el, sA.el);
    const YA = [], Yo = [];
    sampleData(M, rng(7), 3 * N).forEach(y => { (Math.hypot(y[0] - CLS[0][0], y[1] - CLS[0][1]) < 1 || Math.hypot(y[0] - CLS[1][0], y[1] - CLS[1][1]) < 1 ? YA : Yo).push(y); });
    let X = [], V = null, hist = [], R = rng(3);
    function dir(x, z, t) {
      const a = sA.v, ec = realCond(z, t); let gx = 0, gy = 0;
      if (sMode.v !== "dm") { const eu = realAll(z, t); gx += (a - 1) * (ec[0] - eu[0]); gy += (a - 1) * (ec[1] - eu[1]); }
      if (sMode.v !== "ca") { const ef = emix(X, H2, z, t); gx += ec[0] - ef[0]; gy += ec[1] - ef[1]; }
      return [gx, gy];
    }
    function reset() { R = rng(3); X = teacherInit(rng(5), realCond); V = null; hist = [[0, meanRadius(X)]]; }
    function stepFn() { const r = dmdStep(X, { dir, tr: TR.full, K: 4, eta: 0.3 }, R); X = r.X; V = r.V; hist.push([pl.step + 1, meanRadius(X)]); }
    function draw() {
      P.clear(); Yo.forEach(y => P.dot(y, 1.5, alpha(css("muted"), 0.25))); YA.forEach(y => P.dot(y, 1.8, alpha(css("ink"), 0.55)));
      X.forEach((x, i) => {
        if (V && i % 5 === 0) { const v = V[i], L = Math.hypot(v[0], v[1]), sc = L > 1.2 ? 1.2 / L : 1; if (L > 1e-3) P.arrow(x, [x[0] + 0.7 * sc * v[0], x[1] + 0.7 * sc * v[1]], alpha(css("term-b"), 0.8), 1.1); }
        P.dot(x, 2.3, css("term-a"));
      });
      P.frame();
      H.draw([{ pts: [[0, 2.2], [200, 2.2]], color: "muted", dash: [2, 4] }, { pts: hist.filter((_, k) => k % 2 === 0).map(([s, v]) => [Math.min(s, 200), Math.min(v, 8)]), color: "term-a" }]);
      const out = X.filter(x => Math.abs(x[0]) > 3.6 || Math.abs(x[1]) > 3.6).length;
      S.read.innerHTML = num("步数", pl.step) + num("平均半径（条件 c 的数据为 2.2）", fmt(meanRadius(X), 2), "ta") +
        num("跑出画面的粒子", out + " / " + N) + num("与条件 c 的数据的能量距离", fmt(energy(X, YA), 3)) +
        `<p class="lab-note">颜色醒目的两团是条件 c 的数据，颜色淡的四团属于其它条件。CA = (α−1)(x̂<sub>cond</sub> − x̂<sub>uncond</sub>) 只依赖老师，把样本推离其它条件；DM = x̂<sub>cond</sub> − x̂<sub>fake</sub> 依赖 fake 对学生分布的跟踪。</p>`;
    }
    const pl = player(S, 200, stepFn, draw, reset);
    S.ctl.append(pl.el, legend([["ink", "条件 c 的数据"], ["muted", "其它条件的数据"], ["term-a", "生成样本"], ["term-b", "更新方向", "line"]]));
    sMode.on(() => pl.reset()); sA.inp.addEventListener("change", () => pl.reset());
    pl.reset();
    return { redraw: draw };
  }

  /* ======================================================
     实验 4：把奖励接进 DMD（DMDR 一类方法）
     ====================================================== */
  function labReward(fig) {
    const S = shell(fig, "实验 · 奖励梯度 + DMD 正则");
    const P = Plot(canvas(S.plots, 520, 520, "数据分布、奖励方向与生成样本"), 520, 520, 3.6);
    const hc = el("div", "lab-hist"); S.plots.appendChild(hc);
    const H = Chart(canvas(hc, 560, 160, "平均奖励随步数变化"), 560, 160, { x0: 0, x1: 200, y0: -0.5, y1: 4, xticks: [0, 50, 100, 150, 200], yticks: [0, 1, 2, 3, 4], xlabel: "步数", ylabel: "平均奖励" });
    const sMode = seg([["rl", "只最大化奖励"], ["dmd", "只用 DMD"], ["both", "DMD + λ·奖励"]], fig.dataset.mode || "both");
    const sL = slider("奖励权重 λ", 0, 0.6, 0.05, 0.2);
    S.ctl.append(el("span", "lab-ctl-name", "生成器的更新方向"), sMode.el, sL.el);
    const Y = sampleData(M, rng(7), N);
    const reward = x => x[0]; // 奖励：越靠右越高（相当于一个只看某种属性的奖励模型）
    let X = [], V = null, hist = [], R = rng(3);
    const dir = (x, z, t) => { if (sMode.v === "rl") return [0, 0]; const er = realAll(z, t), ef = emix(X, H2, z, t); return [er[0] - ef[0], er[1] - ef[1]]; };
    const add = () => sMode.v === "dmd" ? [0, 0] : [sMode.v === "rl" ? Math.max(sL.v, 0.05) : sL.v, 0];
    const meanR = () => X.reduce((s, x) => s + reward(x), 0) / X.length;
    function reset() { R = rng(3); X = teacherInit(rng(5)); V = null; hist = [[0, meanR()]]; }
    function stepFn() { const r = dmdStep(X, { dir, add, tr: TR.full, K: 4, eta: 0.3 }, R); X = r.X; V = r.V; hist.push([pl.step + 1, meanR()]); }
    function bg(P) { // 奖励的等值线：竖直的浅色条带
      const ctx = P.ctx;
      for (let i = 0; i < 12; i++) { const x0 = -3.6 + i * 0.6; ctx.fillStyle = alpha(css("accent"), 0.012 + 0.006 * i); ctx.fillRect(P.X(x0), 0, P.X(x0 + 0.6) - P.X(x0), P.H); }
      P.arrow([1.6, 3.2], [3.2, 3.2], alpha(css("accent"), 0.9), 1.6); P.text("奖励增大", P.X(1.6), P.Y(3.2) - 8, css("accent"));
    }
    function draw() {
      drawCloud(P, Y, X, V, { bg });
      H.draw([{ pts: [[0, 0], [200, 0]], color: "muted", dash: [2, 4] }, { pts: hist.filter((_, k) => k % 2 === 0).map(([s, v]) => [Math.min(s, 200), Math.max(-0.5, Math.min(v, 4))]), color: "term-a" }]);
      const cnt = modeCounts(X), off = offManifold(X);
      S.read.innerHTML = num("步数", pl.step) + num("平均奖励（老师的分布约为 0）", fmt(meanR(), 2), "ta") +
        num("离开数据流形的粒子", off + " / " + N, off > N / 3 ? "tb" : "") + num("各模式粒子数（右侧两个奖励最高）", cnt.join(" · ")) +
        `<p class="lab-note">奖励 r(x) = x 坐标，只要往右走就能一直涨分。只最大化奖励时样本会离开数据所在的区域，这就是奖励投机（reward hacking）；DMD 项在样本偏离老师分布时产生回拉的力，于是样本留在模式上，只是质量向高奖励的模式集中。</p>`;
    }
    const pl = player(S, 200, stepFn, draw, reset);
    S.ctl.append(pl.el, legend([["muted", "数据样本"], ["term-a", "生成样本"], ["term-b", "更新方向", "line"], ["accent", "奖励方向", "line"]]));
    sMode.on(() => pl.reset()); sL.inp.addEventListener("change", () => pl.reset());
    pl.reset();
    return { redraw: draw };
  }

  FL._dmd = { emix, dmdStep, energy, modeCounts };
  FL.register("dmd", labDMD);
  FL.register("ttur", labTTUR);
  FL.register("cfg", labCFG);
  FL.register("reward", labReward);
})();
