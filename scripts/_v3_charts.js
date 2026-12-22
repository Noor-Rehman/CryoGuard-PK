/* ============================================================
   CryoGuard-PK v3 - themed SVG charts (all series = real data)
   ============================================================ */
var CG = {};
function svgEl(w, h) {
  return '<svg viewBox="0 0 ' + w + ' ' + h + '" preserveAspectRatio="xMidYMid meet" ' +
    'style="width:100%;height:100%;display:block" font-family="Segoe UI,Arial,sans-serif">';
}
function groups(hist, n) {          /* fold 4096 bins into n groups */
  var per = hist.length / n, out = [];
  for (var i = 0; i < n; i++) {
    var s = 0;
    for (var j = 0; j < per; j++) s += hist[i * per + j];
    out.push(s);
  }
  return out;
}
function linePath(vals, X, Y) {
  return 'M ' + vals.map(function (v, i) { return X(i).toFixed(1) + ' ' + Y(v).toFixed(1); }).join(' L ');
}

/* ---------------- donut (risk overview, live) ---------------- */
CG.donut = function (d, atRisk) {
  var r = 47, cx = 60, cy = 60, circ = 2 * Math.PI * r;
  var segs = [[d[0], '#2ecc71'], [d[1], '#f5c518'], [d[2], '#ef4444'], [d[3], '#a855f7']];
  var parts = [], off = 0;
  segs.forEach(function (s) {
    var frac = Math.max(s[0], 0) / 100;
    var dash = Math.max(circ * frac - 2.5, frac > 0 ? 0.5 : 0);
    if (dash > 0) {
      parts.push('<circle cx="60" cy="60" r="' + r + '" fill="none" stroke="' + s[1] +
        '" stroke-width="15" stroke-dasharray="' + dash.toFixed(2) + ' ' + (circ - dash).toFixed(2) +
        '" stroke-dashoffset="' + (-off).toFixed(2) + '" transform="rotate(-90 60 60)"/>');
    }
    off += circ * frac;
  });
  return '<svg width="120" height="120" viewBox="0 0 120 120">' + parts.join('') +
    '<text x="60" y="58" text-anchor="middle" font-size="23" font-weight="800" fill="#fff">' +
    atRisk + '%</text><text x="60" y="76" text-anchor="middle" font-size="10.5" fill="#8fb3e0">' +
    'At Risk</text></svg>';
};

/* ---------------- overview: IF vs AE score distribution ---------------- */
CG.ovHist = function (host) {
  if (!host) return;
  var W = 340, H = 104, L = 26, R = 6, T = 5, B = 16;
  var n = 64;
  var sIf = groups(D.models.if.hist, n), sAe = groups(D.models.ae.hist, n),
      sDl = groups(D.models.dl.hist, n), sUn = groups(D.models.un.hist, n);
  var max = Math.max.apply(null, sIf.concat(sAe).concat(sDl).concat(sUn));
  var X = function (i) { return L + i * (W - L - R) / (n - 1); };
  var Y = function (v) { return H - B - Math.sqrt(v / max) * (H - T - B); };
  var grid = '';
  [0, .5, 1].forEach(function (g) {
    var y = T + g * (H - T - B);
    grid += '<line x1="' + L + '" y1="' + y + '" x2="' + (W - R) + '" y2="' + y +
      '" stroke="rgba(255,255,255,.08)"/>';
  });
  var xlab = '';
  [0, .25, .5, .75, 1].forEach(function (v) {
    var x = L + v * (W - L - R);
    xlab += '<text x="' + x + '" y="' + (H - 4) + '" font-size="7.5" fill="#6d93c7" ' +
      'text-anchor="middle">' + v + '</text>';
  });
  host.innerHTML = svgEl(W, H) +
    '<defs><linearGradient id="ovg" x1="0" y1="0" x2="0" y2="1">' +
    '<stop offset="0" stop-color="#2fa8ff" stop-opacity=".38"/>' +
    '<stop offset="1" stop-color="#2fa8ff" stop-opacity=".02"/></linearGradient></defs>' +
    grid + xlab +
    '<path d="' + linePath(sIf, X, Y) + ' L ' + X(n - 1) + ' ' + (H - B) + ' L ' + L + ' ' +
    (H - B) + ' Z" fill="url(#ovg)"/>' +
    '<path d="' + linePath(sIf, X, Y) + '" fill="none" stroke="#2fa8ff" stroke-width="2"/>' +
    '<path d="' + linePath(sAe, X, Y) + '" fill="none" stroke="#22e0c8" stroke-width="1.8" ' +
    'stroke-dasharray="5 4"/>' +
    '<path d="' + linePath(sDl, X, Y) + '" fill="none" stroke="#ff6ec7" stroke-width="1.4"/>' +
    '<path d="' + linePath(sUn, X, Y) + '" fill="none" stroke="#a78bfa" stroke-width="1.4"/>' +
    '<text x="' + (W - R) + '" y="' + (T + 8) + '" font-size="7.5" fill="#6d93c7" ' +
    'text-anchor="end">score &rarr; &middot; sqrt density</text></svg>';
};

/* ---------------- analytics: 3 distributions + live thresholds ------- */
CG.hist = function (host) {
  if (!host) return;
  var W = 470, H = 232, L = 46, R = 10, T = 10, B = 30;
  var n = 128;
  var sIf = groups(D.models.if.hist, n), sAe = groups(D.models.ae.hist, n),
      sDl = groups(D.models.dl.hist, n), sUn = groups(D.models.un.hist, n),
      sEn = groups(D.models.ens.hist, n);
  var max = Math.max.apply(null, sIf.concat(sAe).concat(sDl).concat(sUn).concat(sEn));
  var X = function (i) { return L + i * (W - L - R) / (n - 1); };
  var Y = function (v) { return H - B - Math.sqrt(v / max) * (H - T - B); };
  var g = '';
  [0, .25, .5, .75, 1].forEach(function (q) {
    var y = H - B - q * (H - T - B);
    g += '<line x1="' + L + '" y1="' + y + '" x2="' + (W - R) + '" y2="' + y +
      '" stroke="rgba(255,255,255,.07)"/>' +
      '<text x="' + (L - 6) + '" y="' + (y + 3) + '" font-size="8.5" fill="#6d93c7" ' +
      'text-anchor="end">' + nf(Math.round(max * q * q)) + '</text>';
    var x = L + q * (W - L - R);
    g += '<text x="' + x + '" y="' + (H - B + 14) + '" font-size="8.5" fill="#6d93c7" ' +
      'text-anchor="middle">' + q + '</text>';
  });
  /* live threshold markers for the active model */
  var t = G.thr[G.model], tl = ['t1', 't2', 't3'], tc = ['#f5c518', '#ef4444', '#a855f7'];
  var vm = '';
  t.forEach(function (v, i) {
    var x = L + v * (W - L - R);
    vm += '<line x1="' + x + '" y1="' + T + '" x2="' + x + '" y2="' + (H - B) +
      '" stroke="' + tc[i] + '" stroke-width="1.6" stroke-dasharray="4 3" opacity=".9"/>' +
      '<text x="' + (x + 3) + '" y="' + (T + 10) + '" font-size="8.5" font-weight="700" ' +
      'fill="' + tc[i] + '">' + tl[i] + ' ' + f(v, 3) + '</text>';
  });
  host.innerHTML = svgEl(W, H) + g + vm +
    '<path d="' + linePath(sIf, X, Y) + '" fill="none" stroke="#2fa8ff" stroke-width="2.1"/>' +
    '<path d="' + linePath(sAe, X, Y) + '" fill="none" stroke="#22e0c8" stroke-width="1.9"/>' +
    '<path d="' + linePath(sDl, X, Y) + '" fill="none" stroke="#ff6ec7" stroke-width="1.7"/>' +
    '<path d="' + linePath(sUn, X, Y) + '" fill="none" stroke="#a78bfa" stroke-width="1.7"/>' +
    '<path d="' + linePath(sEn, X, Y) + '" fill="none" stroke="#f5a623" stroke-width="1.7" ' +
    'stroke-dasharray="6 4"/>' +
    '<text x="' + ((L + W - R) / 2) + '" y="' + (H - 4) + '" font-size="9" fill="#8fb3e0" ' +
    'text-anchor="middle">anomaly score (0-1, uncalibrated)</text>' +
    '<text x="10" y="' + ((H - B + T) / 2) + '" font-size="9" fill="#8fb3e0" ' +
    'text-anchor="middle" transform="rotate(-90 10 ' + ((H - B + T) / 2) + ')">' +
    'pixels / 32 bins (sqrt)</text></svg>';
};

/* ---------------- analytics: IF vs AE scatter ---------------- */
CG.scatter = function (host) {
  if (!host) return;
  var W = 470, H = 232, L = 46, R = 12, T = 10, B = 32;
  var X = function (v) { return L + v * (W - L - R); };
  var Y = function (v) { return H - B - v * (H - T - B); };
  var g = '';
  [0, .25, .5, .75, 1].forEach(function (q) {
    g += '<line x1="' + X(q) + '" y1="' + T + '" x2="' + X(q) + '" y2="' + (H - B) +
      '" stroke="rgba(255,255,255,.06)"/>' +
      '<line x1="' + L + '" y1="' + Y(q) + '" x2="' + (W - R) + '" y2="' + Y(q) +
      '" stroke="rgba(255,255,255,.06)"/>' +
      '<text x="' + X(q) + '" y="' + (H - B + 14) + '" font-size="8.5" fill="#6d93c7" ' +
      'text-anchor="middle">' + q + '</text>' +
      '<text x="' + (L - 6) + '" y="' + (Y(q) + 3) + '" font-size="8.5" fill="#6d93c7" ' +
      'text-anchor="end">' + q + '</text>';
  });
  var pts = '';
  var n = D.scatter.if.length;
  for (var i = 0; i < n; i++) {
    pts += '<circle cx="' + X(D.scatter.if[i]).toFixed(1) + '" cy="' +
      Y(D.scatter.ae[i]).toFixed(1) + '" r="2" fill="' + CATC[D.scatter.cat[i] - 1] +
      '" fill-opacity=".62"/>';
  }
  host.innerHTML = svgEl(W, H) + g +
    '<line x1="' + X(0) + '" y1="' + Y(0) + '" x2="' + X(1) + '" y2="' + Y(1) +
    '" stroke="rgba(255,255,255,.28)" stroke-dasharray="5 5"/>' + pts +
    '<text x="' + ((L + W - R) / 2) + '" y="' + (H - 4) + '" font-size="9" fill="#8fb3e0" ' +
    'text-anchor="middle">IsolationForest score</text>' +
    '<text x="11" y="' + ((H - B + T) / 2) + '" font-size="9" fill="#8fb3e0" ' +
    'text-anchor="middle" transform="rotate(-90 11 ' + ((H - B + T) / 2) + ')">' +
    'Autoencoder score</text></svg>';
};

/* ---------------- lake: bars by epoch + loss/gain ---------------- */
CG.lake = function (host) {
  if (!host) return;
  var W = 470, H = 224, L = 44, R = 10, T = 16, B = 34;
  var km20 = D.lake.km_first || D.lake.km20, km22 = D.lake.km_last || D.lake.km22;
  var lost = D.lake.loss * 1e-4, gain = D.lake.gain * 1e-4;
  var delta = (km22 - km20) / km20 * 100;
  var bars = [
    { l: '2020 area', v: km20, c: '#2fa8ff' },
    { l: '2026 area', v: km22, c: '#22e0c8' },
    { l: 'Lost', v: lost, c: '#ef4444' },
    { l: 'New', v: gain, c: '#2ecc71' }
  ];
  var max = Math.max(km20, km22, lost, gain) * 1.22;
  var bw = (W - L - R) / bars.length;
  var s = '';
  [0, .5, 1].forEach(function (q) {
    var y = H - B - q * (H - T - B);
    s += '<line x1="' + L + '" y1="' + y + '" x2="' + (W - R) + '" y2="' + y +
      '" stroke="rgba(255,255,255,.07)"/>' +
      '<text x="' + (L - 6) + '" y="' + (y + 3) + '" font-size="8.5" fill="#6d93c7" ' +
      'text-anchor="end">' + f(max * q, 1) + '</text>';
  });
  bars.forEach(function (b, i) {
    var hgt = (b.v / max) * (H - T - B);
    var x = L + i * bw + bw * 0.2, w = bw * 0.6, y = H - B - hgt;
    s += '<rect x="' + x + '" y="' + y + '" width="' + w + '" height="' + hgt +
      '" rx="4" fill="' + b.c + '" opacity=".88"/>' +
      '<text x="' + (x + w / 2) + '" y="' + (y - 5) + '" font-size="10" font-weight="800" ' +
      'fill="#eaf3ff" text-anchor="middle">' + f(b.v, 3) + '</text>' +
      '<text x="' + (x + w / 2) + '" y="' + (H - B + 14) + '" font-size="9" fill="#8fb3e0" ' +
      'text-anchor="middle">' + b.l + '</text>';
  });
  var dpos = delta >= 0;
  var dcol = dpos ? '#2ecc71' : '#ef4444';
  var dfill = dpos ? 'rgba(46,204,113,.18)' : 'rgba(239,68,68,.18)';
  var dstroke = dpos ? 'rgba(46,204,113,.6)' : 'rgba(239,68,68,.6)';
  var dsign = dpos ? '+' : '';
  /* delta badge between first two bars */
  var bx = L + bw * 0.5 + 6;
  s += '<rect x="' + bx + '" y="' + (T + 2) + '" width="74" height="20" rx="10" ' +
    'fill="' + dfill + '" stroke="' + dstroke + '"/>' +
    '<text x="' + (bx + 37) + '" y="' + (T + 16) + '" font-size="11" font-weight="800" ' +
    'fill="' + dcol + '" text-anchor="middle">' + dsign + f(delta, 1) + '%</text>' +
    '<text x="' + (L - 34) + '" y="' + ((H - B + T) / 2) + '" font-size="9" fill="#8fb3e0" ' +
    'text-anchor="middle" transform="rotate(-90 ' + (L - 34) + ' ' + ((H - B + T) / 2) + ')">' +
    'km&sup2;</text></svg>';
  host.innerHTML = svgEl(W, H) + s;
};

/* ---------------- slope: top-10 units by area ---------------- */
CG.slope = function (host) {
  if (!host) return;
  var rows = D.hotspots.slice().sort(function (a, b) { return b.area_m2 - a.area_m2; }).slice(0, 10);
  var W = 470, H = 224, L = 44, R = 54, T = 8, B = 22;
  var max = rows[0].area_m2 * 1.06;
  var bh = (H - T - B) / rows.length;
  var s = '';
  var mmax = Math.max.apply(null, rows.map(function (r) { return Math.abs(r.mean_dVV_dB); }));
  rows.forEach(function (r, i) {
    var w = (r.area_m2 / max) * (W - L - R);
    var y = T + i * bh + bh * 0.16, h = bh * 0.62;
    var heat = Math.abs(r.mean_dVV_dB) / (mmax || 1);
    var col = heat > 0.75 ? '#ef4444' : heat > 0.5 ? '#f5a623' : '#2fa8ff';
    s += '<text x="' + (L - 6) + '" y="' + (y + h * 0.75) + '" font-size="8.6" fill="#8fb3e0" ' +
      'text-anchor="end">#' + r.rank + '</text>' +
      '<rect x="' + L + '" y="' + y + '" width="' + w + '" height="' + h + '" rx="4" ' +
      'fill="' + col + '" opacity=".85"/>';
    var lab = f(r.area_m2 / 1e6, 2) + ' km&sup2; &middot; ' + f(r.mean_dVV_dB, 1) + ' dB';
    var lw = lab.length * 4.9;
    if (L + w + lw + 10 <= W) {           /* label outside the bar */
      s += '<text x="' + (L + w + 6) + '" y="' + (y + h * 0.78) + '" font-size="8.8" ' +
        'font-weight="700" fill="#eaf3ff">' + lab + '</text>';
    } else {                              /* label inside the bar */
      s += '<text x="' + (L + w - 7) + '" y="' + (y + h * 0.78) + '" font-size="8.8" ' +
        'font-weight="700" fill="#06121f" text-anchor="end">' + lab + '</text>';
    }
  });
  s += '<text x="' + ((L + W - R) / 2) + '" y="' + (H - 5) + '" font-size="9" fill="#8fb3e0" ' +
    'text-anchor="middle">area (km&sup2;) &middot; bar colour = |mean &Delta;VV| intensity</text></svg>';
  host.innerHTML = svgEl(W, H) + s;
};

/* ---------------- performance view (PDC benchmark, step 18) ------------- */
var PMODE = {
  blas: { c: '#4ea1ff', n: 'BLAS threads' },
  threads: { c: '#48bb78', n: 'thread pool' },
  processes: { c: '#ed8936', n: 'process pool' },
  numba: { c: '#b794f4', n: 'Numba prange' },
  opencl: { c: '#fc8181', n: 'OpenCL iGPU' }
};
CG.perfStats = function () {
  var P = D.perf; if (!P) return;
  var s = P.results.strong || [];
  if (s.length) {
    var best = s.reduce(function (a, b) { return b.t_mean < a.t_mean ? b : a; });
    var top = s.reduce(function (a, b) {
      return (b.speedup_ref || 0) > (a.speedup_ref || 0) ? b : a; });
    var e1 = $('#pf-speed'); if (e1) e1.textContent = f(top.speedup_ref, 2) + '\u00d7';
    var e2 = $('#pf-mode');
    if (e2) e2.textContent = (PMODE[best.mode] ? PMODE[best.mode].n : best.mode) +
      ' p=' + best.p;
    var e2b = $('#pf-mode-lb');
    if (e2b) e2b.textContent = 'fastest configuration \u00b7 T_p = ' +
      f(best.t_mean, 2) + ' s (parallel wall time)';
    var e5 = $('#pf-cnt');
    if (e5) e5.textContent = nf(s.length) + ' rows \u00b7 ' +
      ((P.machine && P.machine.cpu_count_logical) || '?') + ' logical CPUs \u00b7 N=' +
      (P.config ? P.config.n_patches_strong : '?') + ' patches';
  }
  var rt = P.best && P.best.resunet;
  var e3 = $('#pf-serial');
  if (e3 && rt) e3.textContent = f(rt.serial_t, 2) + ' s';
  var g = P.cpu_vs_gpu && (P.cpu_vs_gpu.resunet || P.cpu_vs_gpu.deepcnn);
  var e4 = $('#pf-gpu');
  if (e4 && g) e4.textContent = f(g.gpu_vs_cpu_serial, 2) + '\u00d7';
  var lg = $('#pf-leg');
  if (lg) lg.innerHTML = Object.keys(PMODE).map(function (k) {
    return '<span><i style="background:' + PMODE[k].c + '"></i>' + PMODE[k].n + '</span>';
  }).join('') + '<span><i style="background:#a0aec0"></i>ideal S_p = p</span>';
};
CG.perfSpeed = function (host) {
  if (!host || !D.perf) return;
  var W = 470, H = 232, L = 40, R = 10, T = 10, B = 30;
  var rows = (D.perf.results.strong || []).filter(function (r) {
    return r.model === 'resunet' && r.speedup_ref === r.speedup_ref; });
  if (!rows.length) { host.innerHTML = ''; return; }
  var ps = rows.map(function (r) { return r.p; });
  var maxP = Math.max.apply(null, ps);
  var maxS = Math.max.apply(null, rows.map(function (r) { return r.speedup_ref; }));
  var top = Math.max(maxP, Math.ceil(maxS)) + 1;
  var X = function (p) { return L + (p / top) * (W - L - R); };
  var Y = function (s) { return H - B - (s / top) * (H - T - B); };
  var g = '';
  [0, 0.25, 0.5, 0.75, 1].forEach(function (q) {
    var s = top * q, y = Y(s);
    g += '<line x1="' + L + '" y1="' + y + '" x2="' + (W - R) + '" y2="' + y +
      '" stroke="rgba(255,255,255,.07)"/>' +
      '<text x="' + (L - 5) + '" y="' + (y + 3) + '" font-size="8.5" fill="#6d93c7" ' +
      'text-anchor="end">' + f(s, 1) + '</text>';
    var x = X(s);
    g += '<text x="' + x + '" y="' + (H - B + 14) + '" font-size="8.5" fill="#6d93c7" ' +
      'text-anchor="middle">' + f(s, 0) + '</text>';
  });
  /* ideal line */
  g += '<line x1="' + X(0) + '" y1="' + Y(0) + '" x2="' + X(top) + '" y2="' + Y(top) +
    '" stroke="#a0aec0" stroke-width="1.3" stroke-dasharray="5 4"/>';
  Object.keys(PMODE).forEach(function (m) {
    var pts = rows.filter(function (r) { return r.mode === m; })
      .sort(function (a, b) { return a.p - b.p; });
    if (!pts.length) return;
    var d = pts.map(function (r, i) {
      return (i ? 'L' : 'M') + X(r.p).toFixed(1) + ' ' + Y(r.speedup_ref).toFixed(1);
    }).join(' ');
    if (pts.length > 1)
      g += '<path d="' + d + '" fill="none" stroke="' + PMODE[m].c +
        '" stroke-width="1.9"/>';
    pts.forEach(function (r) {
      g += '<circle cx="' + X(r.p).toFixed(1) + '" cy="' + Y(r.speedup_ref).toFixed(1) +
        '" r="3" fill="' + PMODE[m].c + '"/>';
      if (r.mode === 'opencl' || r.p === top - 1)
        g += '<text x="' + (X(r.p) + 5).toFixed(1) + '" y="' +
          (Y(r.speedup_ref) - 4).toFixed(1) + '" font-size="8.5" font-weight="700" ' +
          'fill="' + PMODE[m].c + '">' + f(r.speedup_ref, 1) + '\u00d7</text>';
    });
  });
  g += '<text x="' + ((L + W - R) / 2) + '" y="' + (H - 4) + '" font-size="9" fill="#8fb3e0" ' +
    'text-anchor="middle">parallel degree p</text>' +
    '<text x="10" y="' + ((H - B + T) / 2) + '" font-size="9" fill="#8fb3e0" ' +
    'text-anchor="middle" transform="rotate(-90 10 ' + ((H - B + T) / 2) + ')">' +
    'speedup S_p</text>';
  host.innerHTML = svgEl(W, H) + g;
};
CG.perfTable = function (host) {
  if (!host || !D.perf) return;
  var s = D.perf.results.strong || [];
  var rows = s.map(function (r) {
    return { net: r.model === 'resunet' ? 'ResU-Net' : 'Deep CNN',
             mode: PMODE[r.mode] ? PMODE[r.mode].n : r.mode, p: r.p,
             t: r.t_mean, sp: r.speedup_ref, ep: r.speedup_ref / r.p,
             kf: (r.karp_flatt === '' || r.karp_flatt === undefined) ? null : r.karp_flatt,
             gm: r.gmac_per_s };
  });
  function fx(d) { return function (v) { return v === null || v === undefined ?
    '\u2014' : f(v, d); }; }
  renderTable(host, [
    { k: 'net', t: 'Net' },
    { k: 'mode', t: 'Mode' },
    { k: 'p', t: 'p', num: true },
    { k: 't', t: 'T_p (s)', num: true, f: fx(3) },
    { k: 'sp', t: 'S_p', num: true, f: function (v) { return f(v, 2) + '\u00d7'; } },
    { k: 'ep', t: 'E_p', num: true, f: fx(2) },
    { k: 'kf', t: 'K\u2013F e_p', num: true, f: fx(3) },
    { k: 'gm', t: 'GMAC/s', num: true, f: fx(2) },
  ], rows, {});
};

/* ---------------- render all + static report fields ---------------- */
function renderCharts() {
  CG.ovHist($('#ovchart'));
  CG.hist($('#c-hist'));
  CG.scatter($('#c-scatter'));
  CG.lake($('#c-lake'));
  CG.slope($('#c-slope'));
  if (D.perf) { CG.perfStats(); CG.perfSpeed($('#c-perfspeed')); CG.perfTable($('#tbl-perf')); }
  var sp = $('#rp-spear'); if (sp) sp.textContent = f(D.metrics.spearman_rho, 4);
  var jc = $('#rp-jacc'); if (jc) jc.textContent = f(D.metrics.top1pct_jaccard, 4);
  var dsp = $('#rp-dlspear'); if (dsp) dsp.textContent = f(D.metrics.dl_spearman_dl_if, 4);
  var djc = $('#rp-dljacc'); if (djc) djc.textContent = f(D.metrics.dl_top1pct_jaccard_dl_if, 4);
  var cl = $('#rp-clim');
  var yrs = (D.timeline && D.timeline.years) || [];
  if (cl && yrs.length) {
    var a = yrs[0], b = yrs[yrs.length - 1];
    cl.textContent = f(a.temp_c, 2) + ' \u2192 ' + f(b.temp_c, 2) +
      ' \u00b0C \u00b7 ' + f(a.precip_mm, 0) + '\u2192' + f(b.precip_mm, 0) + ' mm';
  }
}
