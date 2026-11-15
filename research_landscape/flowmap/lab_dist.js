// 分布层面从头训练分支 · 交互实验
// 把生成样本当作粒子：每一步按漂移场 V 移动 x ← x + η·V(x)。这对应 Drifting / W-Flow 的训练目标
// ‖f(ε) − sg(f(ε) + ηV)‖² 在"网络足够灵活"时的理想极限：网络的输出就是这些粒子。
(function () {
  "use strict";
  const FL = window.FlowLab; if (!FL || !FL.ui) return;
  const { rng, MODELS, post, EX, sampleData, Plot, Chart, shell, canvas, slider, seg, legend, el, fmt, css, alpha } = FL.ui;

  /* ---------------- 漂移场 ---------------- */
  const d2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;

  // Drifting：归一化核（softmax，logit = −‖x−y‖/τ）的吸引减排斥；排斥项去掉自身（对角屏蔽）
  function fieldDrift(X, Y, o) {
    const tau = o.tau, A = o.a, B = o.b, out = [];
    for (let i = 0; i < X.length; i++) {
      const x = X[i];
      let mx = -Infinity; const lp = Y.map(y => { const v = -Math.sqrt(d2(x, y)) / tau; if (v > mx) mx = v; return v; });
      let s = 0, px = 0, py = 0; lp.forEach((l, j) => { const w = Math.exp(l - mx); s += w; px += w * Y[j][0]; py += w * Y[j][1]; });
      const vp = [px / s - x[0], py / s - x[1]];
      let mq = -Infinity; const lq = X.map((z, l) => { if (l === i) return -Infinity; const v = -Math.sqrt(d2(x, z)) / tau; if (v > mq) mq = v; return v; });
      let sq = 0, qx = 0, qy = 0; lq.forEach((l, j) => { if (l === -Infinity) return; const w = Math.exp(l - mq); sq += w; qx += w * X[j][0]; qy += w * X[j][1]; });
      const vm = [qx / sq - x[0], qy / sq - x[1]];
      out.push([A * vp[0] - B * vm[0], A * vp[1] - B * vm[1]]);
    }
    return out;
  }
  // MMD 的 Wasserstein 梯度场（高斯核，未归一化）：V = E_p ∇k − E_q ∇k
  function fieldMMD(X, Y, o) {
    const s2 = o.sigma * o.sigma, out = [];
    for (let i = 0; i < X.length; i++) {
      const x = X[i]; let ax = 0, ay = 0, rx = 0, ry = 0;
      for (const y of Y) { const k = Math.exp(-d2(x, y) / (2 * s2)); ax += k * (y[0] - x[0]); ay += k * (y[1] - x[1]); }
      for (let l = 0; l < X.length; l++) { if (l === i) continue; const z = X[l], k = Math.exp(-d2(x, z) / (2 * s2)); rx += k * (z[0] - x[0]); ry += k * (z[1] - x[1]); }
      out.push([o.gain * (ax / Y.length - rx / (X.length - 1)) / s2, o.gain * (ay / Y.length - ry / (X.length - 1)) / s2]);
    }
    return out;
  }
  // 熵正则 OT 的重心映射（对数域 Sinkhorn，均匀权重）
  function bary(X, Y, eps, iters, warm) {
    const n = X.length, m = Y.length, C = new Float64Array(n * m);
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) C[i * m + j] = 0.5 * d2(X[i], Y[j]);
    let f = warm && warm.f && warm.f.length === n ? warm.f : new Float64Array(n), g = warm && warm.g && warm.g.length === m ? warm.g : new Float64Array(m);
    const la = -Math.log(n), lb = -Math.log(m);
    for (let it = 0; it < iters; it++) {
      for (let i = 0; i < n; i++) { let mx = -Infinity; for (let j = 0; j < m; j++) { const v = lb + (g[j] - C[i * m + j]) / eps; if (v > mx) mx = v; } let s = 0; for (let j = 0; j < m; j++) s += Math.exp(lb + (g[j] - C[i * m + j]) / eps - mx); f[i] = -eps * (mx + Math.log(s)); }
      for (let j = 0; j < m; j++) { let mx = -Infinity; for (let i = 0; i < n; i++) { const v = la + (f[i] - C[i * m + j]) / eps; if (v > mx) mx = v; } let s = 0; for (let i = 0; i < n; i++) s += Math.exp(la + (f[i] - C[i * m + j]) / eps - mx); g[j] = -eps * (mx + Math.log(s)); }
    }
    const T = [];
    for (let i = 0; i < n; i++) { let s = 0, tx = 0, ty = 0; for (let j = 0; j < m; j++) { const w = Math.exp(lb + (f[i] + g[j] - C[i * m + j]) / eps); s += w; tx += w * Y[j][0]; ty += w * Y[j][1]; } T.push([tx / s, ty / s]); }
    if (warm) { warm.f = f; warm.g = g; }
    return T;
  }
  // Sinkhorn 散度的 WGF 速度：V = T_{q,p}(x) − T_{q,q'}(x)，自传输用两批估计（W-Flow 的 two-batch）
  function fieldSinkhorn(X, Y, o, st) {
    st.w1 = st.w1 || {}; st.k = (st.k || 0) + 1;
    const Tp = bary(X, Y, o.eps, 30, st.w1);
    // 自传输项：每一步把粒子随机分成两批（相当于 W-Flow 每步重新抽一批独立样本），避免自己和自己匹配
    const R = rng(1000 + st.k), idx = X.map((_, i) => i);
    for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(R.u() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    const h = Math.floor(idx.length / 2), A = idx.slice(0, h), B = idx.slice(h);
    const TA = bary(A.map(i => X[i]), B.map(i => X[i]), o.eps, 30), TB = bary(B.map(i => X[i]), A.map(i => X[i]), o.eps, 30);
    const Tq = new Array(X.length); A.forEach((i, k) => { Tq[i] = TA[k]; }); B.forEach((i, k) => { Tq[i] = TB[k]; });
    return X.map((x, i) => [Tp[i][0] - Tq[i][0], Tp[i][1] - Tq[i][1]]);
  }
  const FIELDS = {
    drift: { name: "Drifting：吸引 − 排斥", f: fieldDrift },
    attract: { name: "只有吸引", f: (X, Y, o) => fieldDrift(X, Y, Object.assign({}, o, { b: 0 })) },
    mmd: { name: "MMD 梯度", f: fieldMMD },
    sinkhorn: { name: "Sinkhorn（W-Flow）", f: fieldSinkhorn }
  };

  /* ---------------- 度量 ---------------- */
  function energy(X, Y) { // 能量距离 2E|X−Y| − E|X−X'| − E|Y−Y'|
    let xy = 0, xx = 0, yy = 0;
    for (const x of X) for (const y of Y) xy += Math.sqrt(d2(x, y));
    for (let i = 0; i < X.length; i++) for (let j = i + 1; j < X.length; j++) xx += Math.sqrt(d2(X[i], X[j]));
    for (let i = 0; i < Y.length; i++) for (let j = i + 1; j < Y.length; j++) yy += Math.sqrt(d2(Y[i], Y[j]));
    return Math.max(0, 2 * xy / (X.length * Y.length) - 2 * xx / (X.length * (X.length - 1)) - 2 * yy / (Y.length * (Y.length - 1)));
  }
  function coverage(M, X) {
    const cnt = M.mus.map(() => 0);
    X.forEach(x => { let b = 0, bd = Infinity; M.mus.forEach((m, k) => { const d = d2(x, m); if (d < bd) { bd = d; b = k; } }); if (Math.sqrt(bd) < 0.6) cnt[b]++; });
    return cnt.filter(c => c >= 0.05 * X.length / M.mus.length * 2.5).length;
  }

  /* ---------------- 粒子面板 ---------------- */
  function Panel(parent, title, field) {
    const box = el("div", "lab-panel"); parent.appendChild(box);
    const cap = el("span", "lab-sub", title); box.appendChild(cap);
    const P = Plot(canvas(box, 360, 360, title + " 的粒子图"), 360, 360, 3.6);
    return { P, cap, field, X: [], st: {}, hist: [], step: 0 };
  }

  function labParticles(fig) {
    const M = MODELS.six;
    const compare = (fig.dataset.compare || "").split(",").filter(Boolean);
    const allowed = (fig.dataset.fields || "drift,attract,mmd,sinkhorn").split(",");
    const S = shell(fig, compare.length ? "实验 · 粒子演化对比" : "实验 · 在漂移场下推动生成样本");
    const twin = el("div", compare.length ? "lab-twin" : "lab-single"); S.plots.appendChild(twin);
    const panels = (compare.length ? compare : [allowed[0]]).map(f => Panel(twin, FIELDS[f].name, f));
    const hc = el("div", "lab-hist"); S.plots.appendChild(hc);
    const H = Chart(canvas(hc, 560, 170, "能量距离随步数变化"), 560, 170, { x0: 0, x1: 200, y0: 0.001, y1: 10, logy: true, xticks: [0, 50, 100, 150, 200], yticks: [0.001, 0.01, 0.1, 1, 10], xlabel: "步数", ylabel: "能量距离" });
    let pick = null;
    if (!compare.length && allowed.length > 1) { pick = seg(allowed.map(f => [f, FIELDS[f].name]), allowed[0]); S.ctl.append(el("span", "lab-ctl-name", "漂移场"), pick.el); }
    const sOff = slider("初始位置偏移（离数据多远）", 0, 5, 0.1, +(fig.dataset.offset || 0));
    const sTau = slider("Drifting 核温度 τ", 0.1, 2, 0.05, 0.5), sA = slider("吸引权重", 0, 2, 0.1, 1), sB = slider("排斥权重", 0, 2, 0.1, 1);
    const sSig = slider("MMD 核宽 σ", 0.2, 2, 0.05, 0.5), sEps = slider("Sinkhorn 熵正则 ε", 0.02, 1, 0.01, 0.1);
    const sEta = slider("步长 η", 0.02, 0.6, 0.02, 0.2);
    S.ctl.append(sOff.el, sTau.el, sA.el, sB.el, sSig.el, sEps.el, sEta.el);
    const btns = el("div", "lab-btns");
    const bRun = el("button", "lab-btn", "开始"), bStep = el("button", "lab-btn", "走一步"), bReset = el("button", "lab-btn", "重置");
    [bRun, bStep, bReset].forEach(b => { b.type = "button"; btns.appendChild(b); });
    S.ctl.append(btns, legend([["muted", "数据样本"], ["term-a", "生成样本（粒子）"], ["term-b", "漂移方向", "line"]]));
    const Y = sampleData(M, rng(7), 180);
    const relevant = () => {
      const fs = new Set(panels.map(p => p.field));
      sTau.el.hidden = !(fs.has("drift") || fs.has("attract")); sA.el.hidden = sB.el.hidden = !fs.has("drift");
      sSig.el.hidden = !fs.has("mmd"); sEps.el.hidden = !fs.has("sinkhorn");
    };
    function reset() {
      const R = rng(19), off = sOff.v;
      panels.forEach(p => { p.X = Array.from({ length: 180 }, () => [off + 0.45 * R.n(), off * 0.4 + 0.45 * R.n()]); p.st = {}; p.hist = [[0, energy(p.X, Y)]]; p.step = 0; p.V = null; });
      draw();
    }
    const opts = () => ({ tau: sTau.v, a: sA.v, b: sB.v, sigma: sSig.v, gain: 1, eps: sEps.v });
    function stepOnce() {
      panels.forEach(p => {
        const V = FIELDS[p.field].f(p.X, Y, opts(), p.st), eta = sEta.v;
        p.V = V; p.X = p.X.map((x, i) => [x[0] + eta * V[i][0], x[1] + eta * V[i][1]]); p.step++;
        if (p.step % 2 === 0 || p.step < 5) p.hist.push([p.step, energy(p.X, Y)]);
      });
    }
    function draw() {
      panels.forEach(p => {
        const P = p.P; P.clear();
        Y.forEach(y => P.dot(y, 1.6, alpha(css("muted"), 0.45)));
        p.X.forEach((x, i) => {
          if (p.V && i % 6 === 0) { const v = p.V[i], L = Math.hypot(v[0], v[1]), sc = L > 1.2 ? 1.2 / L : 1; P.arrow(x, [x[0] + 0.6 * sc * v[0], x[1] + 0.6 * sc * v[1]], alpha(css("term-b"), 0.8), 1.1); }
          P.dot(x, 2.3, css("term-a"));
        });
        P.frame();
      });
      H.draw(panels.map((p, i) => ({ pts: p.hist.map(([s, e]) => [Math.min(s, 200), Math.max(e, 0.001)]), color: i ? "term-b" : "term-a", dash: i ? [4, 3] : null })));
      const rows = panels.map((p, i) => {
        const mv = p.V ? p.V.reduce((s, v) => s + Math.hypot(v[0], v[1]), 0) / p.V.length : 0;
        return `<div class="lab-num"><span>${compare.length ? FIELDS[p.field].name + " · " : ""}能量距离</span><b class="mono ${i ? "tb" : "ta"}">${fmt(p.hist[p.hist.length - 1][1], 3)}</b></div>
          <div class="lab-num"><span>覆盖到的模式 / 平均漂移大小</span><b class="mono">${coverage(M, p.X)}/6 · ${fmt(mv, 3)}</b></div>`;
      }).join("");
      S.read.innerHTML = `<div class="lab-num"><span>步数</span><b class="mono">${panels[0].step}</b></div>${rows}<p class="lab-note">${fig.dataset.note || "粒子代表「网络足够灵活时」的生成样本。能量距离越小，生成分布越接近数据；漂移大小趋于 0 说明到达了平衡点，但不一定是正确的平衡点。"}</p>`;
    }
    let timer = null;
    function run() { if (timer) return; bRun.textContent = "暂停"; const loop = () => { stepOnce(); draw(); if (panels[0].step >= 200) { stop(); return; } timer = setTimeout(loop, 30); }; loop(); }
    function stop() { clearTimeout(timer); timer = null; bRun.textContent = "开始"; }
    bRun.addEventListener("click", () => timer ? stop() : run());
    bStep.addEventListener("click", () => { stop(); stepOnce(); draw(); });
    bReset.addEventListener("click", () => { stop(); reset(); });
    if (pick) pick.on(v => { stop(); panels[0].field = v; panels[0].cap.textContent = FIELDS[v].name; relevant(); reset(); });
    sOff.inp.addEventListener("change", () => { stop(); reset(); });
    relevant(); reset();
    return { redraw: draw };
  }

  /* ======================================================
     IMM：只匹配一阶矩不够
     ====================================================== */
  function labMoments(fig) {
    const M = MODELS.six, S = shell(fig, "实验 · 一阶矩匹配 vs MMD");
    const P = Plot(canvas(S.plots, 520, 520, "目标分布与模型分布"), 520, 520, 3.6);
    const kind = seg([["point", "全部塌到均值"], ["blob", "一团高斯"], ["two", "只覆盖两个模式"], ["right", "正确分布"]], "point");
    const sM = slider("每组粒子数 M", 1, 64, 1, 8, v => String(v));
    S.ctl.append(el("span", "lab-ctl-name", "模型分布 q"), kind.el, sM.el, legend([["muted", "目标分布 p"], ["term-b", "模型分布 q"]]));
    function sampleQ(R, n) {
      if (kind.v === "point") return Array.from({ length: n }, () => [0.02 * R.n(), 0.02 * R.n()]);
      if (kind.v === "blob") return Array.from({ length: n }, () => [1.6 * R.n(), 1.6 * R.n()]);
      if (kind.v === "two") return Array.from({ length: n }, () => { const k = R.u() < 0.5 ? 0 : 3; return [M.mus[k][0] + M.S * R.n(), M.mus[k][1] + M.S * R.n()]; });
      return sampleData(M, R, n);
    }
    const lap = (a, b) => Math.exp(-Math.sqrt(d2(a, b)));
    function mmd2(X, Y) { // 无偏估计（Laplace 核）
      const n = X.length, m = Y.length; let xx = 0, yy = 0, xy = 0;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) xx += lap(X[i], X[j]);
      for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) if (i !== j) yy += lap(Y[i], Y[j]);
      for (const x of X) for (const y of Y) xy += lap(x, y);
      return (n > 1 ? xx / (n * (n - 1)) : 0) + (m > 1 ? yy / (m * (m - 1)) : 0) - 2 * xy / (n * m);
    }
    function draw() {
      const R = rng(29), Mn = Math.round(sM.v);
      const big = 2000, Pp = sampleData(M, R, 500), Qq = sampleQ(R, 500);
      P.clear(); Pp.forEach(p => P.dot(p, 1.6, alpha(css("muted"), 0.45))); Qq.forEach(q => P.dot(q, 2, alpha(css("term-b"), 0.7))); P.frame();
      const mp = [0, 0], mq = [0, 0]; const Pb = sampleData(M, R, big), Qb = sampleQ(R, big);
      Pb.forEach(p => { mp[0] += p[0] / big; mp[1] += p[1] / big; }); Qb.forEach(q => { mq[0] += q[0] / big; mq[1] += q[1] / big; });
      const first = (mp[0] - mq[0]) ** 2 + (mp[1] - mq[1]) ** 2;
      const est = []; for (let r = 0; r < 60; r++) est.push(Mn > 1 ? mmd2(sampleQ(R, Mn), sampleData(M, R, Mn)) : NaN);
      const ok = est.filter(x => !isNaN(x)), mean = ok.length ? ok.reduce((a, b) => a + b, 0) / ok.length : NaN, sd = ok.length ? Math.sqrt(ok.reduce((a, b) => a + (b - mean) ** 2, 0) / ok.length) : NaN;
      const ref = mmd2(sampleQ(R, 300), sampleData(M, R, 300));
      S.read.innerHTML = `<div class="lab-num"><span>一阶矩差 ‖E<sub>p</sub>x − E<sub>q</sub>x‖²</span><b class="mono">${fmt(first, 3)}</b></div>
        <div class="lab-num"><span>MMD²（大样本参照）</span><b class="mono tb">${fmt(ref, 3)}</b></div>
        <div class="lab-num"><span>M 个粒子估计 MMD² · 均值 ± 标准差</span><b class="mono">${Mn > 1 ? fmt(mean, 3) + " ± " + fmt(sd, 3) : "M=1 无法估计"}</b></div>
        <p class="lab-note">"全部塌到均值"时一阶矩差几乎为 0，只看均值的目标察觉不到问题；MMD 用了所有阶的矩，明显不为 0。M=1 时组内没有其它粒子，MMD 的"同组排斥"项消失，这就是论文说一致性模型是"单粒子"特例的含义。M 越大估计越稳，但在固定批大小下组数变少。</p>`;
    }
    kind.on(draw); sM.inp.addEventListener("change", draw); draw();
    return { redraw: draw };
  }

  /* ======================================================
     DiffRatio：分类器估计密度比，梯度就是 score 差
     ====================================================== */
  function labRatio(fig) {
    const S = shell(fig, "实验 · 用分类器估计密度比的梯度（一维）");
    const C = canvas(S.plots, 560, 420, "密度与密度比梯度的曲线");
    const W = 560, H = 420, dpr = Math.min(2, window.devicePixelRatio || 1); C.width = W * dpr; C.height = H * dpr; const ctx = C.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const sMu = slider("生成分布均值 μ_q", -2, 2, 0.1, 0.4), sSd = slider("生成分布标准差 σ_q", 0.3, 2, 0.05, 0.8), sT = slider("加噪水平（噪声标准差）", 0.05, 1.5, 0.05, 0.7);
    const bTrain = el("button", "lab-btn", "重新训练分类器"); bTrain.type = "button";
    S.ctl.append(sMu.el, sSd.el, sT.el, bTrain, legend([["muted", "数据分布 p_t"], ["term-b", "生成分布 q_t"], ["ink", "真实 ∇log(q_t/p_t)", "line"], ["term-a", "分类器估计", "line"]]));
    const N = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
    const comps = [[-2, 0.35], [2, 0.35]];
    function dens(t, mu, sd) {
      const p = x => comps.reduce((a, [m, s]) => a + 0.5 * N(x, m, Math.hypot(s, t)), 0);
      const dp = x => comps.reduce((a, [m, s]) => { const v = s * s + t * t; return a + 0.5 * N(x, m, Math.sqrt(v)) * (-(x - m) / v); }, 0);
      const vq = sd * sd + t * t, q = x => N(x, mu, Math.sqrt(vq)), sq = x => -(x - mu) / vq;
      return { p, q, grad: x => sq(x) - dp(x) / p(x) };
    }
    let model = null;
    function train() {
      const t = sT.v, mu = sMu.v, sd = sSd.v, R = rng(37), n = 1500;
      const xp = Array.from({ length: n }, () => { const c = comps[R.u() < 0.5 ? 0 : 1]; return c[0] + c[1] * R.n() + t * R.n(); });
      const xq = Array.from({ length: n }, () => mu + sd * R.n() + t * R.n());
      const K = 25, cs = Array.from({ length: K }, (_, k) => -5 + 10 * k / (K - 1)), h = 0.6;
      const feat = x => cs.map(c => Math.exp(-0.5 * ((x - c) / h) ** 2));
      const Fp = xp.map(feat), Fq = xq.map(feat);
      const w = new Float64Array(K + 1), m1 = new Float64Array(K + 1), m2 = new Float64Array(K + 1);
      for (let it = 1; it <= 900; it++) {
        const g = new Float64Array(K + 1);
        const acc = (F, y) => F.forEach(f => { let z = w[K]; for (let k = 0; k < K; k++) z += w[k] * f[k]; const pr = 1 / (1 + Math.exp(-z)), e = pr - y; for (let k = 0; k < K; k++) g[k] += e * f[k]; g[K] += e; });
        acc(Fp, 1); acc(Fq, 0);
        for (let k = 0; k <= K; k++) { const gk = g[k] / (2 * n) + 5e-4 * w[k]; m1[k] = 0.9 * m1[k] + 0.1 * gk; m2[k] = 0.999 * m2[k] + 0.001 * gk * gk; w[k] -= 0.08 * (m1[k] / (1 - 0.9 ** it)) / (Math.sqrt(m2[k] / (1 - 0.999 ** it)) + 1e-8); }
      }
      // 分类器 c(x) = P(数据 | x)，logit = log p/q；所以 ∇log(q/p) = −∇logit
      model = { grad: x => { let s = 0; cs.forEach((c, k) => { s += w[k] * Math.exp(-0.5 * ((x - c) / h) ** 2) * (-(x - c) / (h * h)); }); return -s; } };
    }
    function draw() {
      if (!model) train();
      const t = sT.v, D = dens(t, sMu.v, sSd.v);
      ctx.fillStyle = css("paper"); ctx.fillRect(0, 0, W, H);
      const L = 40, R = W - 14, xm = x => L + (x + 5) / 10 * (R - L);
      const top = [14, 160], bot = [190, H - 30];
      const ys = []; for (let i = 0; i <= 300; i++) ys.push(-5 + 10 * i / 300);
      const pm = Math.max(...ys.map(D.p), ...ys.map(D.q));
      const curve = (f, y0, y1, scale, color, w, dash) => { ctx.beginPath(); ctx.setLineDash(dash || []); ys.forEach((x, i) => { const v = f(x); const y = (y0 + y1) / 2 - v * scale; i ? ctx.lineTo(xm(x), Math.max(y0, Math.min(y1, y))) : ctx.moveTo(xm(x), Math.max(y0, Math.min(y1, y))); }); ctx.strokeStyle = color; ctx.lineWidth = w || 2; ctx.stroke(); ctx.setLineDash([]); };
      const dcurve = (f, color) => { ctx.beginPath(); ys.forEach((x, i) => { const y = top[1] - f(x) / pm * (top[1] - top[0]); i ? ctx.lineTo(xm(x), y) : ctx.moveTo(xm(x), y); }); ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.stroke(); };
      ctx.strokeStyle = css("rule"); ctx.lineWidth = 1; [top[1], (bot[0] + bot[1]) / 2].forEach(y => { ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(R, y); ctx.stroke(); });
      dcurve(D.p, css("muted")); dcurve(D.q, css("term-b"));
      const gm = Math.max(1, ...ys.map(x => Math.abs(D.grad(x))).filter(v => isFinite(v)).sort((a, b) => a - b).slice(0, 280));
      const sc = ((bot[1] - bot[0]) / 2) / gm;
      curve(D.grad, bot[0], bot[1], sc, css("ink"), 2);
      curve(model.grad, bot[0], bot[1], sc, css("term-a"), 2, [5, 4]);
      ctx.font = "12px Inter, sans-serif"; ctx.fillStyle = css("muted"); ctx.textAlign = "left";
      ctx.fillText("加噪后的密度", L, top[0] + 4); ctx.fillText("密度比的梯度 ∇log(q_t/p_t)  = s_q − s_p", L, bot[0] - 4);
      ctx.textAlign = "center"; [-4, -2, 0, 2, 4].forEach(v => ctx.fillText(String(v), xm(v), H - 10));
      // 在 q 的样本处比较
      let e = 0, n = 0, z = 0; ys.forEach(x => { const wq = D.q(x); if (wq < 1e-3) return; const a = D.grad(x), b = model.grad(x); if (!isFinite(a)) return; e += wq * (a - b) ** 2; z += wq * a * a; n += wq; });
      S.read.innerHTML = `<div class="lab-num"><span>在生成样本处的相对误差</span><b class="mono ta">${fmt(Math.sqrt(e / Math.max(z, 1e-9)), 2)}</b></div><p class="lab-note">分类器只用两堆样本训练，没有用到任何 score 网络，但它的 logit 的导数就近似给出了 s<sub>q</sub> − s<sub>p</sub>，这正是 DMD 类方法要的梯度。加噪水平很小、两个分布几乎不重叠时，分类器很快饱和，梯度估计变差：这就是要在多个噪声水平上估计密度比的原因。</p>`;
    }
    const retrain = () => { model = null; draw(); };
    [sMu, sSd, sT].forEach(s => s.inp.addEventListener("change", retrain)); bTrain.addEventListener("click", retrain);
    FL.ui.later(draw);
    return { redraw: draw };
  }

  /* ======================================================
     Priming：初始化对分布后训练速度的影响
     ====================================================== */
  function labPriming(fig) {
    const M = MODELS.six, S = shell(fig, "实验 · 重建预训练的噪声水平如何影响后训练");
    const twin = el("div", "lab-twin"); S.plots.appendChild(twin);
    const pA = Panel(twin, "s = 1 预训练（只学到数据均值）", "drift"), pB = Panel(twin, "s = 0.8 预训练", "drift");
    const hc = el("div", "lab-hist"); S.plots.appendChild(hc);
    const H = Chart(canvas(hc, 560, 170, "能量距离随步数变化"), 560, 170, { x0: 0, x1: 120, y0: 0.001, y1: 10, logy: true, xticks: [0, 30, 60, 90, 120], yticks: [0.001, 0.01, 0.1, 1, 10], xlabel: "后训练步数", ylabel: "能量距离" });
    const fsel = seg([["drift", "Drifting 场（局部核）"], ["sinkhorn", "Sinkhorn 场（全局 OT）"]], "drift");
    const btns = el("div", "lab-btns"), bRun = el("button", "lab-btn", "开始后训练"), bReset = el("button", "lab-btn", "重置");
    [bRun, bReset].forEach(b => { b.type = "button"; btns.appendChild(b); });
    S.ctl.append(el("span", "lab-ctl-name", "后训练用的漂移场"), fsel.el, btns, legend([["muted", "数据样本"], ["term-a", "生成样本"]]));
    const Y = sampleData(M, rng(7), 160);
    function reset() {
      const R = rng(23), eps = Array.from({ length: 160 }, () => [R.n(), R.n()]);
      // 重建预训练学到 E[x | x_s]；一步生成时把纯噪声 ε 当作 x_s 送进去。s=1 时 x_s 与 x 无关，E[x | x_s] 就是数据均值
      pA.X = eps.map(e => [0.02 * e[0], 0.02 * e[1]]);
      pB.X = eps.map(e => EX(M, e, 0.8));
      [pA, pB].forEach(p => { p.field = fsel.v; p.st = {}; p.step = 0; p.hist = [[0, energy(p.X, Y)]]; p.V = null; });
      draw();
    }
    function draw() {
      [pA, pB].forEach(p => { p.P.clear(); Y.forEach(y => p.P.dot(y, 1.6, alpha(css("muted"), 0.45))); p.X.forEach(x => p.P.dot(x, 2.3, css("term-a"))); p.P.frame(); });
      H.draw([{ pts: pA.hist, color: "muted", dash: [4, 3] }, { pts: pB.hist, color: "term-a" }]);
      const firstBelow = p => { const h = p.hist.find(([, e]) => e < 0.02); return h ? h[0] + " 步" : "未达到"; };
      S.read.innerHTML = `<div class="lab-num"><span>能量距离（s=1 / s=0.8）</span><b class="mono">${fmt(pA.hist[pA.hist.length - 1][1], 3)} / <span class="ta">${fmt(pB.hist[pB.hist.length - 1][1], 3)}</span></b></div>
        <div class="lab-num"><span>降到 0.02 以下所需步数</span><b class="mono">${firstBelow(pA)} / <span class="ta">${firstBelow(pB)}</span></b></div>
        <div class="lab-num"><span>覆盖到的模式</span><b class="mono">${coverage(M, pA.X)}/6 · <span class="ta">${coverage(M, pB.X)}/6</span></b></div>
        <p class="lab-note">用局部的 Drifting 场时，起点决定一切：从均值出发的粒子长时间困在少数模式里，而 s=0.8 的起点十步左右就对上了。换成全局的 Sinkhorn 场，两者都很快，因为 OT 配对不依赖"附近有没有数据"。粒子相当于理想网络，只能说明"初始输出分布的影响"；论文用 Jacobian 对齐解释网络层面的机制，这一点粒子模拟体现不了。</p>`;
    }
    let timer = null;
    const stop = () => { clearTimeout(timer); timer = null; bRun.textContent = "开始后训练"; };
    bRun.addEventListener("click", () => {
      if (timer) { stop(); return; }
      bRun.textContent = "暂停";
      const loop = () => {
        [pA, pB].forEach(p => { const V = FIELDS[p.field].f(p.X, Y, { tau: 0.3, a: 1, b: 1, eps: 0.1 }, p.st), eta = 0.2; p.X = p.X.map((x, i) => [x[0] + eta * V[i][0], x[1] + eta * V[i][1]]); p.step++; if (p.step % 2 === 0 || p.step < 6) p.hist.push([p.step, energy(p.X, Y)]); });
        draw(); if (pA.step >= 120) { stop(); return; } timer = setTimeout(loop, 30);
      };
      loop();
    });
    bReset.addEventListener("click", () => { stop(); reset(); });
    fsel.on(() => { stop(); reset(); });
    reset();
    return { redraw: draw };
  }

  FL._dist = { FIELDS, energy, coverage, fieldSinkhorn, bary };
  FL.register("particles", labParticles);
  FL.register("moments", labMoments);
  FL.register("ratio", labRatio);
  FL.register("priming", labPriming);
})();
