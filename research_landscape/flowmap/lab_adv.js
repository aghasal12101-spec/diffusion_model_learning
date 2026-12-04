// 对抗 flow 深读分支的交互实验（依赖 lab.js 与 lab_more.js）
// 记号：z_t = (1−t)x + tε，t=1 为噪声、t=0 为数据。
(function () {
  "use strict";
  const FL = window.FlowLab; if (!FL || !FL.ui || !FL._more) return;
  const { rng, MODELS, EX, sampleData, Plot, shell, canvas, slider, seg, legend, el, fmt, css, alpha } = FL.ui;
  const { ode, vel, postSample } = FL._more;
  const num = (k, v, cls) => `<div class="lab-num"><span>${k}</span><b class="mono ${cls || ""}">${v}</b></div>`;

  /* ======================================================
     实验：CAFM 判别器能看见哪些误差（闭式最优判别器）
     数据 x ~ N(0, s²I)，各时刻边缘 p_t = N(0, σ_t² I)，真实速度 v = k(t) z。
     判别器限制在多项式函数类 D(z,t) = Σ θ_k φ_k(z,t)，LS 目标对 θ 是二次的，最优解闭式可得。
     ====================================================== */
  const S0 = 0.5;
  const sig2 = t => (1 - t) * (1 - t) * S0 * S0 + t * t;
  const kv = t => (t - (1 - t) * S0 * S0) / sig2(t);
  const rot = z => [-z[1], z[0]];

  // 特征：x^a y^b t^c，a+b ≤ 3，c ≤ 2；返回值、对 x、y、t 的偏导
  const MON = []; for (let a = 0; a <= 3; a++) for (let b = 0; a + b <= 3; b++) for (let c = 0; c <= 2; c++) MON.push([a, b, c]);
  const pw = (v, n) => n <= 0 ? 1 : Math.pow(v, n);
  function feats(z, t) {
    const [x, y] = z, F = [], Fx = [], Fy = [], Ft = [];
    for (const [a, b, c] of MON) {
      F.push(pw(x, a) * pw(y, b) * pw(t, c));
      Fx.push(a ? a * pw(x, a - 1) * pw(y, b) * pw(t, c) : 0);
      Fy.push(b ? b * pw(x, a) * pw(y, b - 1) * pw(t, c) : 0);
      Ft.push(c ? c * pw(x, a) * pw(y, b) * pw(t, c - 1) : 0);
    }
    return { F, Fx, Fy, Ft };
  }
  function solve(A, b) { // 高斯消元（带部分主元）
    const n = b.length, M = A.map((r, i) => [...r, b[i]]);
    for (let i = 0; i < n; i++) {
      let p = i; for (let r = i + 1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[p][i])) p = r;
      [M[i], M[p]] = [M[p], M[i]];
      const d = M[i][i] || 1e-12;
      for (let r = 0; r < n; r++) if (r !== i) { const f = M[r][i] / d; if (f) for (let c = i; c <= n; c++) M[r][c] -= f * M[i][c]; }
    }
    return M.map((r, i) => r[n] / (r[i] || 1e-12));
  }

  function labIdent(fig) {
    const S = shell(fig, "实验 · CAFM 判别器能看见哪些误差");
    const P = Plot(canvas(S.plots, 520, 520, "生成器速度推出来的粒子与真实边缘"), 520, 520, 2.6);
    const kind = seg([["rot", "旋转误差"], ["rad", "径向误差"], ["mix", "两者叠加"]], fig.dataset.kind || "rot");
    const sW = slider("误差强度 w", 0, 1.5, 0.05, +(fig.dataset.w || 1));
    const sT = slider("观察时刻 t（从 t=1 积分到这里）", 0, 0.95, 0.01, 0);
    S.ctl.append(kind.el, sW.el, sT.el, legend([["muted", "真实边缘 p_t 的样本"], ["term-b", "沿生成器速度 G 积分出的粒子"], ["ink", "真实 ODE 轨迹", "line"], ["term-b", "G 的轨迹（同一起点）", "line"]]));

    const R = rng(11), N = 5000, CP = 1e-3;
    // 训练判别器用的样本（固定）：x, ε, t
    const SMP = [];
    for (let i = 0; i < N; i++) {
      const x = [S0 * R.n(), S0 * R.n()], e = [R.n(), R.n()], t = 0.01 + 0.98 * R.u();
      SMP.push({ z: [(1 - t) * x[0] + t * e[0], (1 - t) * x[1] + t * e[1]], vb: [e[0] - x[0], e[1] - x[1]], t });
    }
    const Ff = SMP.map(s => feats(s.z, s.t));
    const starts = []; for (let i = 0; i < 700; i++) starts.push([R.n(), R.n()]);
    const traceIdx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    const D = MON.length;

    function G(z, t, w, k) {
      const v = kv(t), g = [v * z[0], v * z[1]];
      if (k === "rot" || k === "mix") { const r = rot(z); g[0] += w * r[0]; g[1] += w * r[1]; }
      if (k === "rad" || k === "mix") { g[0] += w * 0.6 * z[0]; g[1] += w * 0.6 * z[1]; }
      return g;
    }
    function optimalD(w, k) {
      const A = Array.from({ length: D }, () => new Array(D).fill(0)), b = new Array(D).fill(0);
      const gr = new Array(D), fk = new Array(D);
      let fm = 0;
      for (let i = 0; i < N; i++) {
        const s = SMP[i], f = Ff[i], g = G(s.z, s.t, w, k);
        for (let j = 0; j < D; j++) {
          const jr = f.Fx[j] * s.vb[0] + f.Fy[j] * s.vb[1] + f.Ft[j];   // 真切向 (v̄, 1)
          const jf = f.Fx[j] * g[0] + f.Fy[j] * g[1] + f.Ft[j];         // 假切向 (G, 1)
          gr[j] = jr; fk[j] = jf; b[j] += (jr - jf) / N;
        }
        for (let p = 0; p < D; p++) for (let q = p; q < D; q++) A[p][q] += (gr[p] * gr[q] + fk[p] * fk[q] + CP * f.F[p] * f.F[q]) / N;
        const kk = kv(s.t), e0 = g[0] - kk * s.z[0], e1 = g[1] - kk * s.z[1]; fm += (e0 * e0 + e1 * e1) / N;
      }
      for (let p = 0; p < D; p++) { A[p][p] += 1e-7; for (let q = 0; q < p; q++) A[p][q] = A[q][p]; }
      const th = solve(A, b);
      const loss = 2 - b.reduce((a, v, j) => a + v * th[j], 0);
      // 生成器梯度信号 |(c − 1) ∇D|
      let sigG = 0;
      for (let i = 0; i < N; i += 5) {
        const s = SMP[i], f = Ff[i], g = G(s.z, s.t, w, k);
        let c = 0, dx = 0, dy = 0;
        for (let j = 0; j < D; j++) { c += th[j] * (f.Fx[j] * g[0] + f.Fy[j] * g[1] + f.Ft[j]); dx += th[j] * f.Fx[j]; dy += th[j] * f.Fy[j]; }
        sigG += Math.abs(c - 1) * Math.hypot(dx, dy) / (N / 5);
      }
      return { loss, sigG, fm };
    }
    function integrate(z, t1, w, k, nStep) {
      let x = z[0], y = z[1]; const h = (1 - t1) / nStep, pts = [[x, y]];
      for (let i = 0; i < nStep; i++) { const t = 1 - i * h, g = G([x, y], t, w, k); x -= h * g[0]; y -= h * g[1]; pts.push([x, y]); }
      return pts;
    }
    const truePt = (z, t1) => { const r = Math.sqrt(sig2(t1)); return [z[0] * r, z[1] * r]; }; // 精确流：缩放
    let cache = null;
    function compute() { cache = { w: sW.v, k: kind.v, ...optimalD(sW.v, kind.v) }; }
    function draw() {
      if (!cache || cache.w !== sW.v || cache.k !== kind.v) compute();
      const w = sW.v, k = kind.v, t1 = sT.v, sd = Math.sqrt(sig2(t1));
      P.clear();
      const R2 = rng(5);
      for (let i = 0; i < 700; i++) P.dot([sd * R2.n(), sd * R2.n()], 1.4, alpha(css("muted"), 0.35));
      const ends = starts.map(z => integrate(z, t1, w, k, 120));
      ends.forEach(p => P.dot(p[p.length - 1], 1.6, alpha(css("term-b"), 0.55)));
      traceIdx.forEach(i => {
        const z = starts[i], tp = []; for (let j = 0; j <= 30; j++) tp.push(truePt(z, 1 - (1 - t1) * j / 30));
        P.poly(tp, alpha(css("ink"), 0.7), 1.2, [3, 3]);
        P.poly(ends[i], alpha(css("term-b"), 0.85), 1.4);
      });
      P.frame();
      const rs = ends.map(p => Math.hypot(p[p.length - 1][0], p[p.length - 1][1]));
      const ms = Math.sqrt(rs.reduce((a, r) => a + r * r, 0) / rs.length / 2);
      const blind = cache.loss > 1.97;
      S.read.innerHTML = num("最优判别器的损失（常数判别器 = 2）", fmt(cache.loss, 3), blind ? "tb" : "ta") +
        num("生成器拿到的梯度信号 |(c−1)∇D|", fmt(cache.sigG, 3), blind ? "tb" : "ta") +
        num("flow matching 损失多出的部分 E‖G−v‖²", fmt(cache.fm, 3)) +
        num(`粒子的标准差 / 真实 σ_t（t=${t1.toFixed(2)}）`, fmt(ms / sd, 3)) +
        `<p class="lab-note">${blind ? "判别器<b>看不见</b>这个误差：它能取到的最好损失就是常数判别器的 2，生成器得不到任何修正。但 flow matching 损失和单条轨迹都明显不同。" : "判别器看见了误差：最优损失低于 2，生成器拿到了非零的修正梯度。"}判别器在含 ${D} 个多项式特征的函数类里精确求最优（${N} 个蒙特卡洛样本）。</p>`;
    }
    kind.on(draw); sW.inp.addEventListener("input", draw); sT.inp.addEventListener("input", draw);
    draw();
    return { redraw: draw };
  }

  /* ======================================================
     实验：CAMF 的"真实端点"是一团云
     ====================================================== */
  function labCondSpread(fig) {
    const M = MODELS.six;
    const S = shell(fig, "实验 · CAMF 的真实端点：条件路径上的一团云");
    const P = Plot(canvas(S.plots, 520, 520, "条件端点云、Euler 端点与 flow map 端点"), 520, 520, 3.6);
    const sT = slider("起点时间 t", 0.2, 1, 0.01, +(fig.dataset.t || 0.8));
    const sD = slider("区间长度 Δ = t − r", 0.02, 1, 0.01, +(fig.dataset.d || 0.4));
    const bNew = el("button", "lab-btn", "换一个起点"); bNew.type = "button";
    const btns = el("div", "lab-btns"); btns.appendChild(bNew);
    S.ctl.append(sT.el, sD.el, btns, legend([["muted", "数据"], ["term-b", "条件端点 z_r（CAMF 的真样本）"], ["term-a", "Euler 端点 z_t − Δ·v(z_t)"], ["ink", "flow map 端点（沿 ODE）"]]));
    const data = sampleData(M, rng(3), 500);
    let seed = 2;
    function draw() {
      const t = sT.v, dlt = Math.min(sD.v, t - 0.002), r = t - dlt, Rr = rng(seed);
      const x0 = sampleData(M, Rr, 1)[0], z = [(1 - t) * x0[0] + t * Rr.n(), (1 - t) * x0[1] + t * Rr.n()];
      const v = vel(z, t), eul = [z[0] - dlt * v[0], z[1] - dlt * v[1]];
      const fmap = r > 0.003 ? ode(z, t, r, Math.max(10, Math.round(80 * dlt))) : EX(M, ode(z, t, 0.003, 60), 0.003);
      const cloud = [];
      for (let i = 0; i < 120; i++) {
        const x = postSample(z, t, Rr), e = [(z[0] - (1 - t) * x[0]) / t, (z[1] - (1 - t) * x[1]) / t];
        cloud.push([(1 - r) * x[0] + r * e[0], (1 - r) * x[1] + r * e[1]]);
      }
      const mean = cloud.reduce((a, p) => [a[0] + p[0] / cloud.length, a[1] + p[1] / cloud.length], [0, 0]);
      const sd = Math.sqrt(cloud.reduce((a, p) => a + (p[0] - mean[0]) ** 2 + (p[1] - mean[1]) ** 2, 0) / cloud.length);
      P.clear(); data.forEach(p => P.dot(p, 1.4, alpha(css("muted"), 0.35)));
      cloud.forEach(p => { P.line(z, p, alpha(css("term-b"), 0.07)); P.dot(p, 2.4, alpha(css("term-b"), 0.75)); });
      const path = [z]; for (let k = 1; k <= 24; k++) path.push(ode(z, t, Math.max(t - dlt * k / 24, 0.003), 4));
      P.poly(path, alpha(css("ink"), 0.75), 1.4, [3, 3]);
      P.arrow(z, eul, css("term-a"), 1.6);
      P.dot(z, 5, null, css("ink")); P.dot(fmap, 5, css("ink")); P.dot(eul, 4.5, null, css("term-a")); P.dot(eul, 2.2, css("term-a"));
      P.frame();
      const d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
      S.read.innerHTML = num("条件端点云的离散程度（标准差）", fmt(sd, 3), "tb") + num(`云的均值离 Euler 端点（抽样误差约 ${fmt(sd / Math.sqrt(cloud.length), 2)}）`, fmt(d(mean, eul), 3)) +
        num("Euler 端点离 flow map 端点", fmt(d(eul, fmap), 3), "ta") + num("云的离散程度 / Δ", fmt(sd / dlt, 3)) +
        `<p class="lab-note">CAMF 把同一对 (x, ε) 在时刻 r 的插值点当作真端点。给定 z_t，它服从一个分布，而不是一个点：均值正是用边缘速度走一步 Euler 的结果，离散程度约为 Δ·√tr Cov(v̄ | z_t)。Δ 越大，这团云越接近"整个后验"，配对信息越少；真正的 flow map 端点一般不在云的中心。</p>`;
    }
    [sT, sD].forEach(s => s.inp.addEventListener("input", draw));
    bNew.addEventListener("click", () => { seed++; draw(); });
    draw();
    return { redraw: draw };
  }

  FL.register("ident", labIdent);
  FL.register("condspread", labCondSpread);
})();
