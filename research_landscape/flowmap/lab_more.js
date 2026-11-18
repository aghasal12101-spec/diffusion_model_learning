// 一致性模型 / 对抗训练 / 拉直轨迹 等分支的交互实验
// 二维实验沿用 lab.js 的高斯混合与 z_t = (1−t)x + tε（t=1 为噪声）；一维实验在网格上精确计算。
(function () {
  "use strict";
  const FL = window.FlowLab; if (!FL || !FL.ui) return;
  const { rng, MODELS, post, EX, sampleData, Plot, Chart, shell, canvas, slider, seg, legend, el, fmt, css, alpha } = FL.ui;
  const num = (k, v, cls) => `<div class="lab-num"><span>${k}</span><b class="mono ${cls || ""}">${v}</b></div>`;
  const M = MODELS.six;
  const f2 = x => (Math.abs(x) < 0.005 ? 0 : x).toFixed(2);

  // 速度 v(z,t) = (z − E[x|z]) / t（z_t = (1−t)x + tε 时，dz/dt = ε − x）
  const vel = (z, t) => { const e = EX(M, z, t); return [(z[0] - e[0]) / t, (z[1] - e[1]) / t]; };
  // RK4 积分 z 从 t 到 s（s < t）
  function ode(z, t, s, n) {
    let x = z[0], y = z[1]; const h = (s - t) / n;
    for (let i = 0; i < n; i++) {
      const a = t + i * h, k1 = vel([x, y], a), k2 = vel([x + h / 2 * k1[0], y + h / 2 * k1[1]], a + h / 2), k3 = vel([x + h / 2 * k2[0], y + h / 2 * k2[1]], a + h / 2), k4 = vel([x + h * k3[0], y + h * k3[1]], a + h);
      x += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); y += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
    }
    return [x, y];
  }
  // 一致性函数 f(z,t)：ODE 积分到 t≈0.002 再取后验均值
  const cons = (z, t) => t <= 0.003 ? EX(M, z, 0.002) : EX(M, ode(z, t, 0.003, Math.max(8, Math.round(60 * t))), 0.003);
  // 从后验 p(x | z_t) 抽样（高斯混合：先抽分量，再抽高斯）
  function postSample(z, t, R) {
    const S2 = M.S * M.S, st2 = (1 - t) * (1 - t) * S2 + t * t, g = (1 - t) * S2 / st2, sd = Math.sqrt(S2 * t * t / st2);
    const lp = M.mus.map(m => { const dx = z[0] - (1 - t) * m[0], dy = z[1] - (1 - t) * m[1]; return -0.5 * (dx * dx + dy * dy) / st2; });
    const mx = Math.max(...lp), w = lp.map(l => Math.exp(l - mx)), s = w.reduce((a, b) => a + b, 0);
    let u = R.u() * s, k = 0; while (k < w.length - 1 && u > w[k]) { u -= w[k]; k++; }
    const m = M.mus[k];
    return [m[0] + g * (z[0] - (1 - t) * m[0]) + sd * R.n(), m[1] + g * (z[1] - (1 - t) * m[1]) + sd * R.n()];
  }

  /* ======================================================
     实验：CD 目标 vs CT 目标（一致性训练的偏差与方差）
     ====================================================== */
  function labCTTarget(fig) {
    const S = shell(fig, "实验 · 一致性蒸馏与一致性训练的目标");
    const P = Plot(canvas(S.plots, 520, 520, "加噪点、ODE 轨迹与两种训练目标"), 520, 520, 3.6);
    const sT = slider("起点时间 t + Δt", 0.2, 1, 0.01, +(fig.dataset.t || 0.6));
    const sD = slider("间隔 Δt", 0.005, 0.5, 0.005, +(fig.dataset.dt || 0.2), v => v.toFixed(3));
    const bNew = el("button", "lab-btn", "换一个起点"); bNew.type = "button";
    const btns = el("div", "lab-btns"); btns.appendChild(bNew);
    S.ctl.append(sT.el, sD.el, btns, legend([["muted", "数据"], ["ink", "起点 z 与它的 ODE 终点"], ["term-a", "CD 目标"], ["term-b", "CT 目标（每个点一次抽样）"]]));
    const data = sampleData(M, rng(3), 500);
    let seed = 6;
    function draw() {
      const t1 = sT.v, dt = Math.min(sD.v, t1 - 0.004), t0 = t1 - dt, R = rng(seed);
      const x0 = sampleData(M, R, 1)[0], z = [(1 - t1) * x0[0] + t1 * R.n(), (1 - t1) * x0[1] + t1 * R.n()];
      const truth = cons(z, t1);
      // CD：用老师速度从 t+Δt 走一步 Euler 到 t，再映射到终点
      const v = vel(z, t1), zc = [z[0] - dt * v[0], z[1] - dt * v[1]], cd = cons(zc, t0);
      // CT：从后验抽 (x, ε)，用同一个 ε 得到 x_t = (1−t)x + tε，再映射到终点
      const ct = [];
      for (let i = 0; i < 60; i++) { const x = postSample(z, t1, R), e = [(z[0] - (1 - t1) * x[0]) / t1, (z[1] - (1 - t1) * x[1]) / t1]; ct.push(cons([(1 - t0) * x[0] + t0 * e[0], (1 - t0) * x[1] + t0 * e[1]], t0)); }
      const mean = ct.reduce((a, p) => [a[0] + p[0] / ct.length, a[1] + p[1] / ct.length], [0, 0]);
      const sd = Math.sqrt(ct.reduce((a, p) => a + (p[0] - mean[0]) ** 2 + (p[1] - mean[1]) ** 2, 0) / ct.length);
      P.clear(); data.forEach(p => P.dot(p, 1.4, alpha(css("muted"), 0.35)));
      const path = [z]; for (let k = 1; k <= 30; k++) path.push(ode(z, t1, t1 * (1 - k / 30) + 0.003 * k / 30, 4));
      P.poly(path, alpha(css("ink"), 0.5), 1.2, [3, 3]);
      ct.forEach(p => { P.line(z, p, alpha(css("term-b"), 0.08)); P.dot(p, 2.6, alpha(css("term-b"), 0.75)); });
      P.dot(z, 5, null, css("ink")); P.dot(truth, 5, css("ink")); P.dot(cd, 4.5, null, css("term-a")); P.dot(cd, 2.2, css("term-a"));
      P.frame();
      const d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
      S.read.innerHTML = num("CD 目标离真实终点", fmt(d(cd, truth), 3), "ta") + num("CT 目标的平均值离真实终点（偏差）", fmt(d(mean, truth), 3), "tb") +
        num("CT 目标的离散程度（标准差）", fmt(sd, 3), "tb") +
        `<p class="lab-note">真实终点是从起点沿老师 ODE 积分到底的结果，也就是一致性函数的值。CD 只走一步 Euler，误差来自离散化；CT 不用老师，用"同一个 ε 少加一点噪声"代替这一步，所以每次抽样落在不同的地方。Δt 越小，两种目标都越接近同一条轨迹。</p>`;
    }
    [sT, sD].forEach(s => s.inp.addEventListener("input", draw));
    bNew.addEventListener("click", () => { seed++; draw(); });
    draw();
    return { redraw: draw };
  }

  /* ======================================================
     实验：前向 KL 与反向 KL（一维，精确计算）
     ====================================================== */
  function labDivergence(fig) {
    const S = shell(fig, "实验 · 用前向 / 反向 KL 拟合一个多峰分布");
    const P = Plot(canvas(S.plots, 560, 300, "目标分布 p 与拟合结果 q"), 560, 300, 1);
    const sL = slider("前向 KL 的比重 λ（0 = 纯反向，1 = 纯前向）", 0, 1, 0.05, +(fig.dataset.lambda || 0));
    const sK = seg([["1", "q 是一个高斯"], ["2", "q 是两个等权高斯"]], fig.dataset.k || "1");
    S.ctl.append(sL.el, el("span", "lab-ctl-name", "学生的容量"), sK.el, legend([["muted", "目标 p（老师的分布）"], ["term-a", "拟合出的 q"]]));
    const X0 = -6, X1 = 6, NG = 481, h = (X1 - X0) / (NG - 1), xs = Array.from({ length: NG }, (_, i) => X0 + i * h);
    const comp = [[-2.4, 0.28, 0.35], [0, 0.44, 0.4], [2.4, 0.28, 0.35]];
    const gauss = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
    const p = xs.map(x => comp.reduce((a, [m, w, s]) => a + w * gauss(x, m, s), 0));
    const EPS = 1e-12;
    function kl(a, b) { let s = 0; for (let i = 0; i < NG; i++) if (a[i] > 1e-14) s += a[i] * Math.log((a[i] + EPS) / (b[i] + EPS)) * h; return s; }
    function qOf(par, K) { return K === 1 ? xs.map(x => gauss(x, par[0], par[1])) : xs.map(x => 0.5 * gauss(x, par[0], par[2]) + 0.5 * gauss(x, par[1], par[2])); }
    function fit(lam, K) {
      const obj = q => lam * kl(p, q) + (1 - lam) * kl(q, p);
      let best = null, bv = Infinity;
      const ms = Array.from({ length: K === 1 ? 49 : 25 }, (_, i) => -3 + i * (6 / (K === 1 ? 48 : 24)));
      const ss = Array.from({ length: 18 }, (_, i) => 0.15 * Math.pow(1.2, i));
      if (K === 1) { for (const m of ms) for (const s of ss) { const v = obj(qOf([m, s], 1)); if (v < bv) { bv = v; best = [m, s]; } } }
      else { for (let i = 0; i < ms.length; i++) for (let j = i; j < ms.length; j++) for (const s of ss) { const v = obj(qOf([ms[i], ms[j], s], 2)); if (v < bv) { bv = v; best = [ms[i], ms[j], s]; } } }
      // 局部细化
      let step = best.map(() => 0.08);
      for (let it = 0; it < 40; it++) {
        let improved = false;
        for (let d = 0; d < best.length; d++) for (const sg of [1, -1]) {
          const c = best.slice(); c[d] += sg * step[d]; if (c[c.length - 1] <= 0.05) continue;
          const v = obj(qOf(c, K)); if (v < bv) { bv = v; best = c; improved = true; }
        }
        if (!improved) step = step.map(s => s / 2);
      }
      return best;
    }
    function draw() {
      const lam = sL.v, K = +sK.v, par = fit(lam, K), q = qOf(par, K);
      const ctx = P.ctx, W = P.W, H = P.H, ymax = 1.1 * Math.max(Math.max(...p), Math.max(...q)), X = x => (x - X0) / (X1 - X0) * W, Y = y => H - 18 - y / ymax * (H - 30);
      ctx.fillStyle = css("paper"); ctx.fillRect(0, 0, W, H);
      ctx.beginPath(); ctx.moveTo(X(X0), Y(0)); xs.forEach((x, i) => ctx.lineTo(X(x), Y(p[i]))); ctx.lineTo(X(X1), Y(0)); ctx.closePath(); ctx.fillStyle = alpha(css("muted"), 0.25); ctx.fill();
      ctx.beginPath(); xs.forEach((x, i) => i ? ctx.lineTo(X(x), Y(q[i])) : ctx.moveTo(X(x), Y(q[i]))); ctx.strokeStyle = css("term-a"); ctx.lineWidth = 2.2; ctx.stroke();
      ctx.strokeStyle = css("rule"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, Y(0) + 0.5); ctx.lineTo(W, Y(0) + 0.5); ctx.stroke();
      comp.forEach(([m]) => P.text(String(m), X(m), H - 4, css("muted"), "center"));
      const covered = comp.filter(([m]) => { const i = Math.round((m - X0) / h); return q[i] > 0.25 * p[i]; }).length;
      S.read.innerHTML = num("前向 KL(p‖q)", fmt(kl(p, q), 3)) + num("反向 KL(q‖p)", fmt(kl(q, p), 3)) +
        num("q 在三个峰上的密度至少有 p 的 1/4", covered + " / 3", "ta") +
        num("q 的参数", K === 1 ? `均值 ${f2(par[0])}，标准差 ${f2(par[1])}` : `均值 ${f2(par[0])} / ${f2(par[1])}，标准差 ${f2(par[2])}`) +
        `<p class="lab-note">前向 KL 在 p 的样本上取期望，q 哪里漏掉了 p 的质量就重罚，所以 q 会张开去盖住所有峰，峰之间也被填上（模糊）。反向 KL 在 q 自己的样本上取期望，q 放在 p 没有质量的地方才重罚，所以 q 宁可只占一个峰（清晰但丢模式）。</p>`;
    }
    sL.inp.addEventListener("change", draw); sL.inp.addEventListener("input", () => { clearTimeout(sL._t); sL._t = setTimeout(draw, 60); }); sK.on(draw);
    draw();
    return { redraw: draw };
  }

  /* ======================================================
     实验：同一个分布，不同的传输映射（GAN 的不唯一性与容量）
     ====================================================== */
  function labTransport(fig) {
    const S = shell(fig, "实验 · 把高斯噪声推成三峰分布的不同映射");
    const box = el("div", "lab-single"); box.style.maxWidth = "none"; S.plots.appendChild(box);
    box.appendChild(el("span", "lab-sub", "映射 G(z)：横轴是噪声 z，纵轴是输出 x"));
    const P1 = Plot(canvas(box, 560, 300, "传输映射曲线"), 560, 300, 1);
    box.appendChild(el("span", "lab-sub", "G(z) 推出的分布（直方图）与目标 p（灰色）"));
    const P2 = Plot(canvas(box, 560, 180, "推前分布直方图"), 560, 180, 1);
    const sMap = seg([["ot", "单调映射（最优传输）"], ["perm", "打乱的映射"]], fig.dataset.map || "ot");
    const sH = slider("生成器的平滑程度 h（0 = 无限容量）", 0, 0.4, 0.01, +(fig.dataset.h || 0));
    S.ctl.append(el("span", "lab-ctl-name", "映射"), sMap.el, sH.el, legend([["muted", "目标分布 p"], ["term-a", "生成器 G"], ["term-b", "落在峰之间的样本", "dot"]]));
    // 目标：三峰混合
    const comp = [[-2.4, 0.3, 0.35], [0, 0.4, 0.35], [2.4, 0.3, 0.35]];
    const gauss = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
    const pd = x => comp.reduce((a, [m, w, s]) => a + w * gauss(x, m, s), 0);
    const GX = Array.from({ length: 2401 }, (_, i) => -6 + i * 0.005), cdf = [];
    let acc = 0; GX.forEach((x, i) => { acc += pd(x) * 0.005; cdf.push(acc); });
    const qf = u => { u = Math.min(Math.max(u, 1e-6), 1 - 1e-6) * acc; let lo = 0, hi = GX.length - 1; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (cdf[m] < u) lo = m; else hi = m; } return GX[hi]; };
    const Phi = z => 0.5 * (1 + erf(z / Math.SQRT2));
    function erf(x) { const s = Math.sign(x); x = Math.abs(x); const t = 1 / (1 + 0.3275911 * x); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return s * y; }
    // 打乱：把 u = Φ(z) 分成 6 段并换位，推前分布不变
    const PERM = [3, 0, 5, 1, 4, 2];
    const permU = u => { const k = Math.min(5, Math.floor(u * 6)); return (PERM[k] + (u * 6 - k)) / 6; };
    const T = z => sMap.v === "ot" ? qf(Phi(z)) : qf(permU(Phi(z)));
    const GH = Array.from({ length: 31 }, (_, i) => { const e = -3 + i * 0.2; return [e, Math.exp(-0.5 * e * e)]; });
    const gw = GH.reduce((a, [, w]) => a + w, 0);
    const G = z => sH.v <= 0 ? T(z) : GH.reduce((a, [e, w]) => a + w * T(z + sH.v * e), 0) / gw;
    const inGap = x => Math.min(...comp.map(([m]) => Math.abs(x - m))) > 0.75;
    function draw() {
      const ZS = Array.from({ length: 601 }, (_, i) => -3 + i * 0.01), xs = ZS.map(G);
      // 映射曲线
      let ctx = P1.ctx, W = P1.W, H = P1.H;
      const X = z => 40 + (z + 3) / 6 * (W - 60), Y = x => H - 16 - (x + 3.6) / 7.2 * (H - 28);
      ctx.fillStyle = css("paper"); ctx.fillRect(0, 0, W, H);
      comp.forEach(([m, , s]) => { ctx.fillStyle = alpha(css("muted"), 0.13); ctx.fillRect(40, Y(m + 2 * s), W - 60, Y(m - 2 * s) - Y(m + 2 * s)); });
      ctx.strokeStyle = css("rule"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(-3), Y(-3)); ctx.lineTo(X(3), Y(3)); ctx.setLineDash([3, 4]); ctx.stroke(); ctx.setLineDash([]);
      ctx.beginPath(); ZS.forEach((z, i) => { const y = Y(Math.max(-3.6, Math.min(3.6, xs[i]))); i ? ctx.lineTo(X(z), y) : ctx.moveTo(X(z), y); }); ctx.strokeStyle = css("term-a"); ctx.lineWidth = 2; ctx.stroke();
      P1.text("z", W - 14, H - 4, css("muted")); P1.text("x", 8, 14, css("muted"));
      [-2.4, 0, 2.4].forEach(m => P1.text(String(m), 6, Y(m) + 4, css("muted")));
      // 直方图
      const R = rng(9), N = 6000, samp = Array.from({ length: N }, () => G(R.n()));
      ctx = P2.ctx; W = P2.W; H = P2.H;
      const bx = x => (x + 4) / 8 * W, nb = 80, bins = new Array(nb).fill(0);
      samp.forEach(x => { const k = Math.floor((x + 4) / 8 * nb); if (k >= 0 && k < nb) bins[k]++; });
      const dens = bins.map(c => c / N / (8 / nb)), ymax = 1.15 * Math.max(...dens, pd(0));
      const Yh = y => H - 14 - y / ymax * (H - 22);
      ctx.fillStyle = css("paper"); ctx.fillRect(0, 0, W, H);
      ctx.beginPath(); ctx.moveTo(bx(-4), Yh(0)); for (let x = -4; x <= 4; x += 0.02) ctx.lineTo(bx(x), Yh(pd(x))); ctx.lineTo(bx(4), Yh(0)); ctx.closePath(); ctx.fillStyle = alpha(css("muted"), 0.28); ctx.fill();
      dens.forEach((d, k) => { const x0 = -4 + k * 8 / nb, mid = x0 + 4 / nb; ctx.fillStyle = inGap(mid) ? alpha(css("term-b"), 0.85) : alpha(css("term-a"), 0.55); ctx.fillRect(bx(x0) + 0.5, Yh(d), W / nb - 1, Yh(0) - Yh(d)); });
      // 度量
      const gap = samp.filter(inGap).length / N;
      let cost = 0, jumps = 0; const R2 = rng(13);
      for (let i = 0; i < 4000; i++) { const z = R2.n(), x = G(z); cost += (x - z) ** 2 / 4000; }
      { const ts = ZS.map(T); let inRun = false; for (let i = 1; i < ZS.length; i++) { const big = Math.abs(ts[i] - ts[i - 1]) > 0.12; if (big && !inRun) jumps++; inRun = big; } }
      const pGap = (() => { let s = 0; for (let x = -6; x <= 6; x += 0.005) if (inGap(x)) s += pd(x) * 0.005; return s; })();
      S.read.innerHTML = num("平均传输代价 E[(G(z) − z)²]", fmt(cost, 2), "ta") +
        num("落在峰之间的样本比例（目标本身约 " + (pGap * 100).toFixed(1) + "%）", (gap * 100).toFixed(1) + "%", gap > 2 * pGap + 0.01 ? "tb" : "") +
        num("映射本身的跳变次数（从一个峰跳到另一个峰）", String(jumps)) +
        `<p class="lab-note">h = 0 时两种映射推出的分布完全一样，判别器分不出来，都是 GAN 的最优解。但单调映射的传输代价最小，这就是最优传输映射（一维时按分位数配对）。把 h 调大，模拟容量有限、只能表示平滑函数的生成器：映射里每一处陡峭的跳变都会被抹平，在峰之间留下样本。</p>`;
    }
    sMap.on(draw); sH.inp.addEventListener("input", () => { clearTimeout(sH._t); sH._t = setTimeout(draw, 40); });
    draw();
    return { redraw: draw };
  }

  /* ======================================================
     实验：1-rectified flow 与 2-rectified flow 的少步采样
     ====================================================== */
  function labReflow(fig) {
    const S = shell(fig, "实验 · Reflow 把轨迹拉直");
    const P = Plot(canvas(S.plots, 520, 520, "噪声、轨迹与采样终点"), 520, 520, 3.6);
    const sM = seg([["1", "1-rectified flow（原始流）"], ["2", "2-rectified flow（reflow 一次）"]], fig.dataset.model || "1");
    const sN = seg([["1", "1 步"], ["2", "2 步"], ["4", "4 步"], ["8", "8 步"]], fig.dataset.steps || "1");
    S.ctl.append(el("span", "lab-ctl-name", "模型"), sM.el, el("span", "lab-ctl-name", "Euler 步数"), sN.el,
      legend([["muted", "数据"], ["rule", "噪声起点", "ring"], ["ink", "轨迹 / 配对直线", "line"], ["term-a", "Euler 采样的终点"]]));
    const data = sampleData(M, rng(3), 500);
    // 1-RF 的配对：噪声 ε 与它的 ODE 终点 X(ε)。2-RF 的速度用这些配对做核回归（相当于一个足够好的网络）
    const R = rng(4), NP = 600, E = [], XX = [];
    for (let i = 0; i < NP; i++) { const e = [R.n(), R.n()]; E.push(e); XX.push(cons(e, 1)); }
    const H = 0.1;
    function v2(z, t) {
      let s = 0, vx = 0, vy = 0;
      for (let j = 0; j < NP; j++) { const zx = (1 - t) * XX[j][0] + t * E[j][0], zy = (1 - t) * XX[j][1] + t * E[j][1], w = Math.exp(-((z[0] - zx) ** 2 + (z[1] - zy) ** 2) / (2 * H * H)); s += w; vx += w * (E[j][0] - XX[j][0]); vy += w * (E[j][1] - XX[j][1]); }
      return s > 1e-300 ? [vx / s, vy / s] : [0, 0];
    }
    const v1 = (z, t) => vel(z, Math.max(t, 0.003));
    function euler(z, N, vf) { let x = z[0], y = z[1]; const pts = [[x, y]]; for (let k = 0; k < N; k++) { const t = 1 - k / N, v = vf([x, y], t); x -= v[0] / N; y -= v[1] / N; pts.push([x, y]); } return pts; }
    const T = rng(9), test = Array.from({ length: 120 }, () => [T.n(), T.n()]), truth = test.map(z => cons(z, 1));
    const paths1 = test.slice(0, 40).map(z => { const p = [z]; for (let k = 1; k <= 24; k++) p.push(ode(z, 1, 1 - 0.997 * k / 24, 3)); return p; });
    // 配对直线的"相交"统计：同一时刻两条直线距离小于 0.03 的点对比例
    let cross = 0, tot = 0;
    for (let i = 0; i < 160; i++) for (let j = i + 1; j < 160; j++) { tot++; for (let k = 1; k < 20; k++) { const t = k / 20, a = [(1 - t) * XX[i][0] + t * E[i][0], (1 - t) * XX[i][1] + t * E[i][1]], b = [(1 - t) * XX[j][0] + t * E[j][0], (1 - t) * XX[j][1] + t * E[j][1]]; if (Math.hypot(a[0] - b[0], a[1] - b[1]) < 0.03) { cross++; break; } } }
    const near = p => Math.min(...M.mus.map(m => Math.hypot(p[0] - m[0], p[1] - m[1])));
    function draw() {
      const two = sM.v === "2", N = +sN.v, vf = two ? v2 : v1;
      const runs = test.map(z => euler(z, N, vf)), ends = runs.map(r => r[r.length - 1]);
      P.clear(); data.forEach(p => P.dot(p, 1.4, alpha(css("muted"), 0.35)));
      if (two) test.slice(0, 40).forEach((z, i) => P.line(z, truth[i], alpha(css("ink"), 0.22), 1));
      else paths1.forEach(p => P.poly(p, alpha(css("ink"), 0.22), 1));
      runs.slice(0, 40).forEach(r => P.poly(r, alpha(css("term-a"), 0.35), 1, [3, 3]));
      test.slice(0, 40).forEach(z => P.dot(z, 2.6, null, css("rule")));
      ends.forEach(p => P.dot(p, 2.6, css("term-a")));
      P.frame();
      const err = ends.reduce((a, p, i) => a + Math.hypot(p[0] - truth[i][0], p[1] - truth[i][1]), 0) / ends.length;
      const off = ends.filter(p => near(p) > 0.6).length;
      S.read.innerHTML = num("终点离 1-RF 精确 ODE 终点的平均距离", fmt(err, 3), "ta") + num("落在数据团外的终点", off + " / " + ends.length, off > 30 ? "tb" : "") +
        num("配对直线在中途几乎相交的点对比例", (100 * cross / tot).toFixed(2) + "%") +
        `<p class="lab-note">1-RF 用解析的边缘速度。2-RF 的速度由 600 对（噪声，1-RF 终点）做核回归得到（带宽 0.1），相当于一个"足够好但有平滑"的网络。两者的目标终点相同：2-RF 学的就是 1-RF 的噪声—终点配对，只是改走直线。</p>`;
    }
    sM.on(draw); sN.on(draw); draw();
    return { redraw: draw };
  }

  FL._more = { ode, cons, vel, postSample };
  FL.register("reflow", labReflow);
  FL.register("transport", labTransport);
  FL.register("cttarget", labCTTarget);
  FL.register("divergence", labDivergence);
})();
