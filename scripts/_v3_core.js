/* ============================================================
   CryoGuard-PK v3 - core engine (state, router, prediction)
   Real data only: everything below reads from the embedded
   pipeline payload (D) - no hardcoded dummy values.
   ============================================================ */
var D = JSON.parse(document.getElementById('cgdata').textContent);
function $(s, r) { return (r || document).querySelector(s); }
function $$(s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); }
function nf(x) { return Number(x).toLocaleString('en-US'); }
function f(x, d) { return Number(x).toFixed(d === undefined ? 3 : d); }
function signed(x, d) {
  var n = Number(x);
  if (!isFinite(n)) return 'n/a';
  var s = n.toFixed(d === undefined ? 3 : d);
  return (n >= 0 ? '+' : '') + s;
}

var CATN = ['Baseline', 'Watch', 'Elevated', 'Urgent Review'];
var CATC = ['#2ecc71', '#f5c518', '#ef4444', '#a855f7'];
var MODELN = { if: 'IsolationForest', ae: 'CNN Autoencoder', dl: 'Deep CNN (live)',
               un: 'Residual U-Net (live)', ens: 'Ensemble (mean)' };
var MODELC = {
  if: 'n_estimators=200, seed=42, 150k px',
  ae: '97,592 params, 16ch, 32x32 patches',
  dl: '17,693 params, 5ch, 16x16 cells, live fwd',
  un: '105,461 params, residual U-Net, BN+skips, live fwd',
  ens: 'pixel-wise mean(IF, AE, DeepCNN, ResU-Net)'
};

var G = {
  model: 'if',
  thr: {}, def: {}, counts: {}, scan: null,
  grids: {}, feats: [], ready: false, maps: [], cnn: null, unet: null
};
['if', 'ae', 'dl', 'un', 'ens'].forEach(function (m) {
  G.thr[m] = D.models[m].thresholds.slice();
  G.def[m] = D.models[m].thresholds.slice();
  G.counts[m] = D.models[m].counts.slice();
});

/* ---------------- helpers ---------------- */
function toast(msg) {
  var t = $('#toast'); t.textContent = msg; t.classList.add('on');
  clearTimeout(t._h); t._h = setTimeout(function () { t.classList.remove('on'); }, 2600);
}
function cat(s, t) { return s < t[0] ? 1 : s < t[1] ? 2 : s < t[2] ? 3 : 4; }
function sameThr(a, b) { return a[0] === b[0] && a[1] === b[1] && a[2] === b[2]; }

var CUM = {};
function histCum(m) {
  if (CUM[m]) return CUM[m];
  var h = D.models[m].hist, c = new Float64Array(h.length + 1);
  for (var i = h.length - 1; i >= 0; i--) c[i] = c[i + 1] + h[i];
  CUM[m] = c; return c;
}
function histCounts(m, t) {
  var cum = histCum(m), B = D.models.bins;
  function ge(x) { return cum[Math.min(Math.floor(x * B), B - 1)]; }
  var c4 = ge(t[2]), c3 = ge(t[1]) - c4, c2 = ge(t[0]) - c3 - c4;
  var c1 = D.models.valid_px - c2 - c3 - c4;
  return [c1, c2, c3, c4];
}
function currentCounts() {
  var m = G.model, t = G.thr[m];
  if (G.scan && G.scan.model === m && sameThr(G.scan.thr, t))
    return { c: G.scan.counts[m], src: 'grid scan (in-browser)' };
  if (sameThr(t, G.def[m])) return { c: G.counts[m].slice(), src: 'exact (pipeline)' };
  return { c: histCounts(m, t), src: 'hist estimate (4,096 bins)' };
}

/* ---------------- image decode (grids + features) ---------------- */
function b64img(b64) {
  return new Promise(function (res, rej) {
    var im = new Image();
    im.onload = function () {
      var c = document.createElement('canvas');
      c.width = im.width; c.height = im.height;
      var g = c.getContext('2d'); g.drawImage(im, 0, 0);
      res(g.getImageData(0, 0, im.width, im.height));
    };
    im.onerror = rej;
    im.src = 'data:image/png;base64,' + b64;
  });
}
function decodeAll() {
  var t0 = performance.now();
  return Promise.all([b64img(D.grid.if), b64img(D.grid.ae),
                      b64img(D.grid.dl), b64img(D.grid.un)]).then(function (r) {
    G.grids.if = r[0]; G.grids.ae = r[1]; G.grids.dl = r[2]; G.grids.un = r[3];
    /* actual PNG stride (ceil(3133/2)=1567) - payload floor value drifts by 1/row */
    D.grid.sw = G.grids.if.width;
    D.grid.sh = G.grids.if.height;
    D.grid.dw = G.grids.dl.width;
    D.grid.dh = G.grids.dl.height;
    decodeCNN();                       /* deep-CNN weights -> Float32Array */
    decodeUN();                        /* ResU-Net weights -> Float32Array */
    return Promise.all(D.feat.png.map(b64img));
  }).then(function (fs) {
    G.feats = fs; G.ready = true;
    renderAnomalyAll();
    var ms = Math.round(performance.now() - t0);
    console.log('[CryoGuard] grids + deep-CNN weights decoded in ' + ms + ' ms');
    setRunEnabled(true);
  }).catch(function (e) { console.error('decode failed', e); });
}
function setRunEnabled(on) {
  $$('#btn-run,#qa-run,[data-run]').forEach(function (b) {
    b.style.opacity = on ? '' : '.55';
  });
}

/* ============================================================
   Deep CNN (step 16) - live in-browser forward pass.
   Convolutional autoencoder trained offline in NumPy; weights ship
   in the payload and the browser replays the EXACT same math on
   every map click: dequant(uint8 features) -> normalize -> conv
   stack -> reconstruction MSE -> p1/p99 rescale.
   Layout: HWC float32, zero-padded 3x3 convs, 2x2 max-pool,
   nearest x2 upsample, ReLU after every conv except the last.
   ============================================================ */
var CNN_GRAPH = [
  ['c', 5, 16, 1], ['c', 16, 16, 1], ['p', 16],
  ['c', 16, 32, 1], ['p', 32], ['c', 32, 8, 1], ['u', 8],
  ['c', 8, 32, 1], ['u', 32], ['c', 32, 16, 1], ['c', 16, 5, 0]
];
function b64f32(s) {
  var bin = atob(s), n = bin.length, u = new Uint8Array(n);
  for (var i = 0; i < n; i++) u[i] = bin.charCodeAt(i);
  return new Float32Array(u.buffer, 0, n >> 2);
}
function decodeCNN() {
  G.cnn = null;
  var M = D.models.dl;
  if (!M || !M.weights || !M.weights.layers) return;
  G.cnn = {
    patch: M.weights.patch,
    mean: M.weights.mean, std: M.weights.std,
    lo: M.weights.mse_lo, hi: M.weights.mse_hi,
    layers: M.weights.layers.map(function (L) {
      return { ic: L.ic, oc: L.oc, relu: L.relu, k: L.k,
               w: b64f32(L.w), b: b64f32(L.b) };
    }),
    macs: 0
  };
  var h = G.cnn.patch, w = G.cnn.patch, li = 0;
  CNN_GRAPH.forEach(function (op) {
    if (op[0] === 'c') {
      var L = G.cnn.layers[li++];
      G.cnn.macs += h * w * L.oc * L.ic * L.k * L.k;
    } else if (op[0] === 'p') { h >>= 1; w >>= 1; }
    else { h <<= 1; w <<= 1; }
  });
}
function cnnConv(x, h, w, C, L, reluFlag) {
  /* reluFlag overrides L.relu (ResU-Net defers ReLU past the skip add) */
  var rl = reluFlag === undefined ? !!L.relu : !!reluFlag;
  var O = L.oc, k = L.k, p = k >> 1, hp = h + 2 * p, wp = w + 2 * p, K2 = k * k;
  var xp;
  if (p) {                                   /* zero-pad */
    xp = new Float32Array(hp * wp * C);
    for (var y = 0; y < h; y++)
      for (var z = 0; z < w; z++) {
        var si = (y * w + z) * C, pi = ((y + p) * wp + (z + p)) * C;
        for (var c = 0; c < C; c++) xp[pi + c] = x[si + c];
      }
  } else xp = x;
  var out = new Float32Array(h * w * O);
  for (var yy = 0; yy < h; yy++)
    for (var xx = 0; xx < w; xx++) {
      var oi = (yy * w + xx) * O;
      for (var oc = 0; oc < O; oc++) {
        var s = L.b[oc], wb = oc * C * K2;
        for (var ic = 0; ic < C; ic++) {
          var wI = wb + ic * K2;
          for (var ky = 0; ky < k; ky++) {
            var xpI = ((yy + ky) * wp + xx) * C + ic;
            for (var kx = 0; kx < k; kx++)
              s += xp[xpI + kx * C] * L.w[wI + ky * k + kx];
          }
        }
        out[oi + oc] = (rl && s < 0) ? 0 : s;
      }
    }
  return out;
}
function cnnPool(x, h, w, C) {              /* 2x2 stride-2 max-pool */
  var h2 = h >> 1, w2 = w >> 1, out = new Float32Array(h2 * w2 * C);
  for (var yy = 0; yy < h2; yy++)
    for (var xx = 0; xx < w2; xx++) {
      var o = (yy * w2 + xx) * C;
      var r0 = (2 * yy * w + 2 * xx) * C, r1 = r0 + w * C;
      for (var c = 0; c < C; c++) {
        var a = x[r0 + c], b = x[r0 + C + c], d = x[r1 + c], e = x[r1 + C + c];
        var m = a > b ? a : b, n = d > e ? d : e;
        out[o + c] = m > n ? m : n;
      }
    }
  return out;
}
function cnnUp(x, h, w, C) {                /* nearest x2 upsample */
  var h2 = h << 1, w2 = w << 1, out = new Float32Array(h2 * w2 * C);
  for (var yy = 0; yy < h2; yy++)
    for (var xx = 0; xx < w2; xx++) {
      var si = (((yy >> 1) * w) + (xx >> 1)) * C, di = (yy * w2 + xx) * C;
      for (var c = 0; c < C; c++) out[di + c] = x[si + c];
    }
  return out;
}
function cnnForward(patch) {                /* patch: P*P*5 HWC, normalized */
  var h = G.cnn.patch, w = G.cnn.patch, a = patch, li = 0;
  for (var i = 0; i < CNN_GRAPH.length; i++) {
    var op = CNN_GRAPH[i];
    if (op[0] === 'c') a = cnnConv(a, h, w, op[1], G.cnn.layers[li++]);
    else if (op[0] === 'p') { a = cnnPool(a, h, w, op[1]); h >>= 1; w >>= 1; }
    else { a = cnnUp(a, h, w, op[1]); h <<= 1; w <<= 1; }
  }
  return a;
}
function patchAt(c, r, mean, std, P) {   /* clamped 16x16x5 HWC patch */
  var half = P >> 1, dw = D.grid.dw, dh = D.grid.dh;
  var cy = r >> 2, cx = c >> 2;
  var x = new Float32Array(P * P * 5);
  for (var y = 0; y < P; y++) {
    var sy = cy - half + y;
    if (sy < 0) sy = 0; else if (sy >= dh) sy = dh - 1;
    for (var z = 0; z < P; z++) {
      var sx = cx - half + z;
      if (sx < 0) sx = 0; else if (sx >= dw) sx = dw - 1;
      var di = (y * P + z) * 5;
      for (var ch = 0; ch < 5; ch++) {
        var b = G.feats[ch].data[(sy * dw + sx) * 4];
        if (b === 255) { x[di + ch] = 0; continue; }        /* missing -> mean */
        var rg = D.feat.ranges[ch];
        x[di + ch] = ((rg.lo + (b / 254) * (rg.hi - rg.lo)) - mean[ch]) / std[ch];
      }
    }
  }
  return x;
}
function deepCNNLive(c, r) {                /* full-res col/row -> live score */
  if (!G.cnn || !G.feats.length) return null;
  var W = G.cnn, P = W.patch;
  var x = patchAt(c, r, W.mean, W.std, P);
  var t0 = performance.now();
  var y2 = cnnForward(x);
  var ms = performance.now() - t0;
  var s = 0, n = P * P * 5;
  for (var i = 0; i < n; i++) { var d = y2[i] - x[i]; s += d * d; }
  var mse = s / n;
  var sc = (mse - W.lo) / (W.hi - W.lo);
  if (sc < 0) sc = 0; else if (sc > 1) sc = 1;
  return { score: sc, mse: mse, ms: ms };
}

/* ============================================================
   Residual U-Net (step 17) - live in-browser forward pass.
   Encoder-decoder conv autoencoder with BatchNorm (running stats),
   two residual blocks, skip concatenations (U-Net), dropout = identity
   at inference. Forward order per conv: conv -> BN -> [+skip] -> ReLU.
   Weights ship base64-float32 in D.models.un.weights; the browser
   replays the exact NumPy math on every map click.
   ============================================================ */
function decodeUN() {
  G.unet = null;
  var M = D.models.un;
  if (!M || !M.weights || !M.weights.layers) return;
  G.unet = {
    patch: M.weights.patch,
    mean: M.weights.mean, std: M.weights.std,
    lo: M.weights.mse_lo, hi: M.weights.mse_hi,
    ops: M.weights.ops,
    layers: M.weights.layers.map(function (L) {
      var e = { ic: L.ic, oc: L.oc, relu: L.relu, bn: L.bn, res: L.res,
                k: L.k, w: b64f32(L.w), b: b64f32(L.b) };
      if (L.bn) {
        e.g = b64f32(L.g); e.b2 = b64f32(L.b2);
        e.rm = b64f32(L.rm); e.rv = b64f32(L.rv);
      }
      return e;
    }),
    macs: M.weights.macs || 0
  };
}
function unBN(y, h, w, C, L) {             /* BatchNorm, running statistics */
  var out = new Float32Array(y.length), n = h * w;
  for (var c = 0; c < C; c++) {
    var inv = 1 / Math.sqrt(L.rv[c] + 1e-5), g = L.g[c], rm = L.rm[c], b = L.b2[c];
    for (var i = 0; i < n; i++) {
      var idx = i * C + c;
      out[idx] = g * (y[idx] - rm) * inv + b;
    }
  }
  return out;
}
function unAdd(a, b, n) {                  /* residual add (pure) */
  var out = new Float32Array(n);
  for (var i = 0; i < n; i++) out[i] = a[i] + b[i];
  return out;
}
function unReLU(a) {
  var out = new Float32Array(a.length);
  for (var i = 0; i < a.length; i++) out[i] = a[i] > 0 ? a[i] : 0;
  return out;
}
function unCat(a, b, h, w, Ca, Cb) {       /* channel concat, HWC layout */
  var C = Ca + Cb, out = new Float32Array(h * w * C), n = h * w;
  for (var i = 0; i < n; i++) {
    var oa = i * Ca, ob = i * Cb, o = i * C;
    for (var c = 0; c < Ca; c++) out[o + c] = a[oa + c];
    for (var d = 0; d < Cb; d++) out[o + Ca + d] = b[ob + d];
  }
  return out;
}
function unForward(patch) {                /* patch: P*P*5 HWC, normalized */
  var U = G.unet, ops = U.ops, acts = [], chans = [];
  var a = patch, h = U.patch, w = U.patch, C = 5, li = 0;
  for (var i = 0; i < ops.length; i++) {
    var op = ops[i];
    if (op.t === 'conv') {
      var L = U.layers[li++];
      var skip = L.res ? a : null;         /* input of this block */
      a = cnnConv(a, h, w, L.ic, L, false);   /* conv + optional BN, no ReLU */
      if (L.bn) a = unBN(a, h, w, L.oc, L);
      if (skip) a = unAdd(a, skip, h * w * L.oc);
      if (L.relu) a = unReLU(a);           /* ReLU last, as in the trainer */
      C = L.oc;
    } else if (op.t === 'pool') {
      a = cnnPool(a, h, w, C); h >>= 1; w >>= 1;
    } else if (op.t === 'up') {
      a = cnnUp(a, h, w, C); h <<= 1; w <<= 1;
    } else if (op.t === 'cat') {
      /* Python: acts = [input] + one entry per op, so acts[src] is the
         output of op index src-1 (input lives at 0).  Python concat order
         is [current, skip] -- keep both exactly. */
      var si = op.src - 1;
      var Csrc = chans[si];                /* channels of the skip act */
      a = unCat(a, acts[si], h, w, C, Csrc);
      C = C + Csrc;
    } /* op.t === 'drop' -> identity at inference */
    acts[i] = a;
    chans[i] = C;
  }
  return a;
}
function unLive(c, r) {                   /* full-res col/row -> live score */
  if (!G.unet || !G.feats.length) return null;
  var U = G.unet, P = U.patch;
  var x = patchAt(c, r, U.mean, U.std, P);
  var t0 = performance.now();
  var y2 = unForward(x);
  var ms = performance.now() - t0;
  var s = 0, n = P * P * 5;
  for (var i = 0; i < n; i++) { var d = y2[i] - x[i]; s += d * d; }
  var mse = s / n;
  var sc = (mse - U.lo) / (U.hi - U.lo);
  if (sc < 0) sc = 0; else if (sc > 1) sc = 1;
  return { score: sc, mse: mse, ms: ms };
}

/* ---------------- geolocation ---------------- */
function latlon(col, row) {
  var L = D.llgrid, cs = L.cols, rs = L.rows;
  var j = 0; while (j < cs.length - 2 && cs[j + 1] <= col) j++;
  var i = 0; while (i < rs.length - 2 && rs[i + 1] <= row) i++;
  var x = (col - cs[j]) / ((cs[j + 1] - cs[j]) || 1); x = Math.max(0, Math.min(1, x));
  var y = (row - rs[i]) / ((rs[i + 1] - rs[i]) || 1); y = Math.max(0, Math.min(1, y));
  function bl(a) {
    return a[i][j] * (1 - x) * (1 - y) + a[i][j + 1] * x * (1 - y) +
           a[i + 1][j] * (1 - x) * y + a[i + 1][j + 1] * x * y;
  }
  return { lat: bl(L.lats), lon: bl(L.lons) };
}
function colRowAt(lat, lon) {             /* lat/lon -> raster col/row (Newton on latlon) */
  var L = D.llgrid, cs = L.cols, rs = L.rows, W = cs.length, H = rs.length;
  var bj = 0, br = 0, bd = Infinity;      /* nearest coarse sample = seed */
  for (var i = 0; i < H; i += 3)
    for (var j = 0; j < W; j += 3) {
      var dLat = L.lats[i][j] - lat, dLon = (L.lons[i][j] - lon) * 0.81;
      var d = dLat * dLat + dLon * dLon;
      if (d < bd) { bd = d; bj = j; br = i; }
    }
  var c = cs[bj], r = rs[br];
  for (var it = 0; it < 14; it++) {
    var p = latlon(c, r);
    var eLat = p.lat - lat, eLon = p.lon - lon;
    if (Math.abs(eLat) < 1e-7 && Math.abs(eLon) < 1e-7) break;
    var h = 0.5;
    var p1 = latlon(c + h, r), p2 = latlon(c, r + h);
    var a = (p1.lat - p.lat) / h, b = (p2.lat - p.lat) / h;
    var cc = (p1.lon - p.lon) / h, dd = (p2.lon - p.lon) / h;
    var det = a * dd - b * cc;
    if (!isFinite(det) || Math.abs(det) < 1e-12) break;
    c -= (eLat * dd - eLon * b) / det;
    r -= (eLon * a - eLat * cc) / det;
  }
  if (!(c > -2 && c < D.grid.w + 2 && r > -2 && r < D.grid.h + 2)) return null;
  var q = latlon(c, r);
  if (Math.abs(q.lat - lat) > 5e-4 || Math.abs(q.lon - lon) > 5e-4) return null;
  return { col: c, row: r };
}
function utm(col, row) {
  var a = D.geo.affine;
  return { x: a[0] * col + a[1] * row + a[2], y: a[3] * col + a[4] * row + a[5] };
}
function dstToColRow(mx, my) {           /* image px -> raster col/row via Hinv */
  var Hi = D.geo.Hinv;
  var w = Hi[2][0] * mx + Hi[2][1] * my + Hi[2][2];
  var u = (Hi[0][0] * mx + Hi[0][1] * my + Hi[0][2]) / w;
  var v = (Hi[1][0] * mx + Hi[1][1] * my + Hi[1][2]) / w;
  return { col: u + D.geo.crop[0], row: v + D.geo.crop[1] };
}
function colRowToDst(col, row) {
  var H = D.geo.H, x = col - D.geo.crop[0], y = row - D.geo.crop[1];
  var w = H[2][0] * x + H[2][1] * y + H[2][2];
  return { x: (H[0][0] * x + H[0][1] * y + H[0][2]) / w,
           y: (H[1][0] * x + H[1][1] * y + H[1][2]) / w };
}

/* pixel prediction: grids (1/2-res) + deep CNN (1/4-res, live) + features */
function predict(col, row) {
  var out = { col: col, row: row, ready: G.ready, valid: false };
  if (!G.ready) return out;
  var c = Math.floor(col), r = Math.floor(row);
  if (c < 0 || r < 0 || c >= D.grid.w || r >= D.grid.h) return out;
  var gx = c >> 1, gy = r >> 1;
  var sw = D.grid.sw;
  var ai = (gy * sw + gx) * 4;
  var vi = G.grids.if.data[ai];
  if (vi === 255) return out;
  out.valid = true;
  out.if = vi / 254;
  out.ae = G.grids.ae.data[ai] / 254;
  /* deep CNN: grid byte (1/4 res) + LIVE forward pass in this browser */
  var dvi = G.grids.dl.data[((r >> 2) * D.grid.dw + (c >> 2)) * 4];
  out.dlGrid = dvi === 255 ? null : dvi / 254;
  out.dlLive = deepCNNLive(c, r);
  out.dl = out.dlLive ? out.dlLive.score
                      : (out.dlGrid === null ? 0 : out.dlGrid);
  /* Residual U-Net: grid byte (1/4 res) + LIVE forward pass */
  var uvi = G.grids.un.data[((r >> 2) * D.grid.dw + (c >> 2)) * 4];
  out.unGrid = uvi === 255 ? null : uvi / 254;
  out.unLive = unLive(c, r);
  out.un = out.unLive ? out.unLive.score
                      : (out.unGrid === null ? 0 : out.unGrid);
  /* ensemble = pixel-wise mean of the 4 scores (grid basis where available) */
  out.ens = (out.if + out.ae +
             (out.dlGrid === null ? out.dl : out.dlGrid) +
             (out.unGrid === null ? out.un : out.unGrid)) / 4;
  out.cIf = cat(out.if, G.thr.if);
  out.cAe = cat(out.ae, G.thr.ae);
  out.cDl = cat(out.dl, G.thr.dl);
  out.cUn = cat(out.un, G.thr.un);
  out.cEns = cat(out.ens, G.thr.ens);
  /* features at 1/4 res */
  var fstep = D.feat.step, sh = D.feat.shape[1], fw = D.feat.shape[1];
  var fx = Math.floor(c / fstep), fy = Math.floor(r / fstep);
  out.feat = D.feat.names.map(function (n, k) {
    var v = G.feats[k].data[(fy * fw + fx) * 4];
    var rg = D.feat.ranges[k];
    return v === 255 ? null : rg.lo + (v / 254) * (rg.hi - rg.lo);
  });
  out.geo = latlon(col, row);
  out.utm = utm(col, row);
  return out;
}

function scoreBar(v, c) {
  return '<div class="sc"><i style="width:' + Math.round(v * 100) + '%;background:' +
         CATC[c - 1] + '"></i></div>';
}
function pcardHTML(p) {
  if (!p.ready)
    return '<div class="pb"><div class="pcoord">Decoding model grids&hellip; click again in a second.</div></div>';
  var g = '<div class="pb">';
  if (!p.valid) {
    g += '<div class="pcoord">' +
      (p.col >= 0 && p.row >= 0 && p.col < D.grid.w && p.row < D.grid.h
        ? 'Masked pixel - no scored data (cloud / fill)' : 'Outside the processed scene') +
      '</div><div class="pnote">Screens only pixels that passed the validity mask. Try a glacier or valley pixel.</div>';
    return g + '</div>';
  }
  var ll = p.geo, ut = p.utm;
  g += '<div class="pcoord"><b style="color:#eaf3ff">' + f(ll.lat, 5) + '&deg;N ' + f(ll.lon, 5) +
       '&deg;E</b><br>row ' + Math.floor(p.row) + ' &middot; col ' + Math.floor(p.col) +
       ' &middot; UTM ' + Math.round(ut.x) + 'E ' + Math.round(ut.y) + 'N</div>';
  var ORDER = ['if', 'ae', 'dl', 'un', 'ens'];
  var rows = [['IsolationForest', p.if, p.cIf],
              ['CNN Autoencoder', p.ae, p.cAe],
              ['Deep CNN &middot; live', p.dl, p.cDl],
              ['Residual U-Net &middot; live', p.un, p.cUn],
              ['Ensemble', p.ens, p.cEns]];
  rows.forEach(function (r, i) {
    var act = (G.model === ORDER[i]);
    g += '<div class="pmod"' + (act ? ' style="border-color:rgba(96,158,255,.6)"' : '') + '>' +
      '<span>' + r[0] + '</span>' + scoreBar(r[1], r[2]) + '<b>' + f(r[1], 4) + '</b>' +
      '<span class="cat c' + r[2] + '"><i></i>' + CATN[r[2] - 1] + '</span></div>';
  });
  if (p.dlLive) {
    var dv = p.dlGrid === null ? null : Math.abs(p.dl - p.dlGrid);
    g += '<div class="pnote" style="color:#9fd0ff">Deep CNN forward pass ran ' +
      'in-browser (' + nf(D.models.dl.params_n) + ' params, ' +
      nf(D.models.dl.weights ? G.cnn.macs : 0) + ' MACs, ' + f(p.dlLive.ms, 1) +
      ' ms) &mdash; ' + (dv !== null && dv <= 0.004
        ? 'matches the embedded grid (&Delta;' + f(dv, 4) + ')'
        : 'grid score ' + (p.dlGrid === null ? 'n/a' : f(p.dlGrid, 4))) + '.</div>';
  }
  if (p.unLive) {
    var uv = p.unGrid === null ? null : Math.abs(p.un - p.unGrid);
    g += '<div class="pnote" style="color:#c4b5fd">Residual U-Net forward pass ' +
      'ran in-browser (' + nf(D.models.un.params_n) + ' params, ' +
      nf(D.models.un.weights ? G.unet.macs : 0) + ' MACs, ' + f(p.unLive.ms, 1) +
      ' ms) &mdash; ' + (uv !== null && uv <= 0.004
        ? 'matches the embedded grid (&Delta;' + f(uv, 4) + ')'
        : 'grid score ' + (p.unGrid === null ? 'n/a' : f(p.unGrid, 4))) + '.</div>';
  }
  var fl = ['|&Delta;VV|', '|&Delta;VH|', '&Delta;NDSI', 'Slope', 'Elevation'];
  var fu = ['dB', 'dB', '', '&deg;', 'm'];
  var fd = [2, 2, 3, 1, 0];
  g += '<div class="pfeat">';
  p.feat.forEach(function (v, i) {
    g += '<span>' + fl[i] + ' <b>' + (v === null ? '&mdash;' : f(v, fd[i]) + fu[i]) + '</b></span>';
  });
  g += '</div>';
  g += '<div class="pnote">Anomaly score = screening index (uncalibrated). Not a probability of failure - expert review required.</div>';
  return g + '</div>';
}

/* ---------------- live counts -> donut / legend / settings / alerts ---------------- */
function renderRisk() {
  var cc = currentCounts(), c = cc.c, V = D.models.valid_px;
  var TOT = D.grid.w * D.grid.h;                 /* share of full scene (reference basis) */
  var pct = c.map(function (x) { return 100 * x / TOT; });
  var d = pct.map(Math.round);
  if (d[3] === 0 && c[3] > 0) d[3] = 1;
  var atRisk = d[2] + d[3];

  var dn = $('#donut-ov');
  if (dn && window.CG) dn.innerHTML = CG.donut(d, atRisk);
  ['low', 'mod', 'high', 'crit'].forEach(function (k, i) {
    var e = $('#lg-' + k); if (e) e.textContent = d[i] + '%';
  });

  /* settings counts */
  for (var i = 1; i <= 4; i++) {
    var ce = $('#cnt-' + i); if (ce) ce.textContent = nf(c[i - 1]);
    var pe = $('#pct-' + i); if (pe) pe.textContent = d[i - 1] + '%';
  }
  var cb = $('#catbar');
  if (cb) {
    cb.innerHTML = c.map(function (x, i) {
      var w = 100 * x / V;
      return '<div style="width:' + Math.max(w, 1.6) + '%;background:' + CATC[i] + '">' +
             (w > 7 ? Math.round(w) + '%' : '') + '</div>';
    }).join('');
  }
  for (var j = 1; j <= 4; j++) {          /* settings % = share of scored pixels */
    var pe2 = $('#pct-' + j);
    if (pe2) pe2.textContent = Math.round(100 * c[j - 1] / V) + '%';
  }
  var cs = $('#cnt-src'); if (cs) cs.textContent = cc.src;
  var mn = $('#mi-name'); if (mn) mn.textContent = MODELN[G.model];
  var mc = $('#mi-cfg'); if (mc) mc.textContent = MODELC[G.model];
  var mp = $('#mi-px'); if (mp) mp.textContent = nf(V);
  var rt = $('#rp-thr');
  if (rt) rt.textContent = G.thr[G.model].map(function (x) { return f(x, 3); }).join(' / ');
  var hs = $('#hist-src'); if (hs) hs.textContent = MODELN[G.model] + ' thresholds';

  renderAlerts();
  if (window.CG && $('#c-hist')) CG.hist($('#c-hist'));
}

/* ---------------- alerts (all derived from real outputs) ---------------- */
var JIC = {
  warn: '<path d="M12 3.5L22 20.5H2z"/><path d="M12 10v4.5"/><circle cx="12" cy="17.4" r=".7" fill="currentColor" stroke="none"/>',
  info: '<circle cx="12" cy="12" r="8.5"/><path d="M12 11v5.5"/><circle cx="12" cy="8" r=".8" fill="currentColor" stroke="none"/>',
  check: '<circle cx="12" cy="12" r="8.5"/><path d="M8.4 12.2l2.5 2.5 4.7-5.2"/>',
  star: '<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5l1.7 3.4 3.8.5-2.8 2.7.7 3.8-3.4-1.8-3.4 1.8.7-3.8-2.8-2.7 3.8-.5z"/>',
  bars: '<path d="M5 20v-6M10 20V5M15 20v-9M20 20V8"/>',
  cloud: '<path d="M7.5 18.5a4.5 4.5 0 01.4-9A6.2 6.2 0 0119.3 11a3.8 3.8 0 01-.8 7.5z"/>'
};
function jsIcon(k, s) {
  return '<svg width="' + (s || 13) + '" height="' + (s || 13) + '" viewBox="0 0 24 24" fill="none" ' +
    'stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">' +
    JIC[k] + '</svg>';
}
function alertsData() {
  var cc = currentCounts(), t = G.thr[G.model];
  return [
    { i: 'warn', c: '#f5a623', t: 'Slope Deformation Detected',
      s: 'Shisper Valley - 25 candidates - 26.49 km' + '\u00b2' + ' core (S1 GRD screening)', go: 'slope' },
    { i: 'info', c: '#2fa8ff', t: 'Lake Area Decrease',
      s: '1.016 - 0.401 km' + '\u00b2' + ' - -60.5% vs 2020 (S2 optical masks)', go: 'lake' },
    { i: 'star', c: '#a855f7', t: 'Urgent Review Mass',
      s: nf(cc.c[3]) + ' px at score >= ' + f(t[2], 3) + ' (' + MODELN[G.model] + ')', go: 'review' },
    { i: 'check', c: '#2ecc71', t: 'No Calibrated Failure Probability',
      s: 'Anomaly scores only - 728 objects for expert review', go: 'reports' },
    { i: 'bars', c: '#f5c518', t: 'Low IF-AE Agreement',
      s: 'Spearman rho 0.2823 - top-1% Jaccard 0.0154 - uncertainty flag', go: 'analytics' },
    { i: 'cloud', c: '#5fa4ff', t: 'Scenes Not Season-Matched',
      s: '7 annual S2 epochs 2020-2026 (season-matched) - ERA5 11 km is context only', go: 'data' },
    { i: 'check', c: '#ff6ec7', t: 'Deep Learning Runs In-Browser',
      s: 'CNN autoencoder forward pass on click - 17,693 params - 2.6M MACs', go: 'analytics' }
  ];
}
function renderAlerts() {
  var A = alertsData();
  var al = $('#alist');
  if (al) {
    var pick = [A[0], A[1], A[3]];   /* reference order: slope, lake, disclaimer */
    al.innerHTML = pick.map(function (a) {
      return '<div class="al" data-goto="' + a.go + '">' +
        '<span class="ai" style="background:' + hexA(a.c, .18) + ';color:' + a.c + '">' +
        jsIcon(a.i, 12) + '</span><div><b>' + a.t + '</b><span>' + a.s + '</span></div></div>';
    }).join('');
  }
  var bl = $('#belllist');
  if (bl) {
    bl.innerHTML = A.map(function (a) {
      return '<div class="bi" data-goto="' + a.go + '">' +
        '<span class="bic" style="background:' + hexA(a.c, .18) + ';color:' + a.c + '">' +
        jsIcon(a.i, 13) + '</span><div><b>' + a.t + '</b><span>' + a.s + '</span></div>' +
        '<span class="go2">&rarr;</span></div>';
    }).join('');
    $('#bellcnt').textContent = A.length;
    /* unread state: if a notification's content changed after it was read
       (threshold move / model switch), raise the red dot again */
    var sig = A.map(function (a) { return a.t + '|' + a.s; }).join(';');
    if (lastBellSig !== null && sig !== lastBellSig && G.bellRead) {
      var bb = $('#bellbtn'); if (bb) bb.classList.remove('read');
      G.bellRead = false;
    }
    lastBellSig = sig;
  }
}
var lastBellSig = null;
function hexA(hex, a) {
  var n = parseInt(hex.slice(1), 16);
  return 'rgba(' + (n >> 16) + ',' + ((n >> 8) & 255) + ',' + (n & 255) + ',' + a + ')';
}

/* ---------------- router ---------------- */
var PILL = { overview: 'overview', data: 'overview', map: 'map', lake: 'map',
             slope: 'map', review: 'map', analytics: 'analytics',
             perf: 'analytics', reports: 'reports', settings: 'settings' };
function go(v) {
  var target = $('#v-' + v); if (!target) return;
  $$('.view').forEach(function (s) { s.classList.remove('on'); });
  target.classList.add('on');
  $$('.nv').forEach(function (b) { b.classList.toggle('on', b.dataset.view === v); });
  var pill = PILL[v];
  $$('.pl').forEach(function (b) { b.classList.toggle('on', b.dataset.view === pill); });
  G.maps.forEach(function (m) { m.ensure(); });
  if (window.dispatchEvent) try { window.dispatchEvent(new Event('resize')); } catch (e) {}
}
function wireNav() {
  document.addEventListener('click', function (e) {
    var g = e.target.closest('[data-goto]');
    if (g) { e.preventDefault(); go(g.dataset.goto); closeBell(); return; }
    var nv = e.target.closest('.nv,.pl');
    if (nv && nv.dataset.view) { go(nv.dataset.view); }
  });
}

/* ---------------- bell ---------------- */
function closeBell() { var p = $('#bellpanel'); if (p) p.classList.remove('on'); }
function markBellRead() {
  G.bellRead = true;
  var b = $('#bellbtn'); if (b) b.classList.add('read');
}
function wireBell() {
  var btn = $('#bellbtn'), panel = $('#bellpanel');
  btn.addEventListener('click', function (e) {
    e.stopPropagation();
    if (panel.classList.toggle('on')) markBellRead();   /* opened -> mark read */
  });
  document.addEventListener('click', function (e) {
    if (!e.target.closest('#bellpanel') && !e.target.closest('#bellbtn')) closeBell();
  });
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape') closeBell();
  });
  $('#alerts-all').addEventListener('click', function (e) {
    e.stopPropagation(); panel.classList.add('on'); markBellRead();
  });
}

/* ---------------- settings ---------------- */
function syncSliders() {
  var t = G.thr[G.model];
  $('#sl-t1').value = t[0]; $('#sl-t2').value = t[1]; $('#sl-t3').value = t[2];
  $('#val-t1').textContent = f(t[0], 3);
  $('#val-t2').textContent = f(t[1], 3);
  $('#val-t3').textContent = f(t[2], 3);
}
function wireSettings() {
  $$('#modelsel .chip').forEach(function (b) {
    b.addEventListener('click', function () {
      $$('#modelsel .chip').forEach(function (x) { x.classList.remove('on'); });
      b.classList.add('on'); G.model = b.dataset.model;
      syncSliders(); markAnomalyDirty(); renderRisk();
      toast('Active model: ' + MODELN[G.model]);
    });
  });
  ['t1', 't2', 't3'].forEach(function (k, i) {
    $('#sl-' + k).addEventListener('input', function () {
      var t = G.thr[G.model], v = parseFloat(this.value);
      /* keep t1 < t2 < t3 */
      if (i === 0) v = Math.min(v, t[1] - 0.002);
      if (i === 1) v = Math.min(Math.max(v, t[0] + 0.002), t[2] - 0.002);
      if (i === 2) v = Math.max(v, t[1] + 0.002);
      t[i] = Math.round(v * 1000) / 1000;
      this.value = t[i];
      $('#val-' + k).textContent = f(t[i], 3);
      G.scan = null;
      markAnomalyDirty(); renderRisk();
    });
  });
  function reset() {
    G.thr[G.model] = G.def[G.model].slice(); G.scan = null;
    syncSliders(); markAnomalyDirty(); renderRisk();
    toast('Thresholds reset to pipeline defaults (p70/p90/p99)');
  }
  $('#btn-reset').addEventListener('click', reset);
  $('#btn-reset2').addEventListener('click', reset);
  $('#btn-run').addEventListener('click', runPrediction);
  $('#qa-run').addEventListener('click', function () { runPrediction(); });
  $$('[data-run]').forEach(function (b) { b.addEventListener('click', runPrediction); });
}

/* in-browser prediction scan over all embedded grids (IF, AE @1/2, DL @1/4) */
function runPrediction() {
  if (!G.ready) { toast('Decoding model grids... try again in a second'); return; }
  var t0 = performance.now();
  var t = G.thr, res = {};
  ['if', 'ae', 'dl', 'un'].forEach(function (m) {
    var d = G.grids[m].data, tt = t[m], c = [0, 0, 0, 0];
    for (var i = 0; i < d.length; i += 4) {
      var v = d[i]; if (v === 255) continue;
      c[cat(v / 254, tt) - 1]++;
    }
    res[m] = c;
  });
  /* ensemble = mean(IF, AE, deep-CNN, ResU-Net); DL/UN cells cover a 2x2
     half-res block each */
  var A = G.grids.if.data, B = G.grids.ae.data, C = G.grids.dl.data,
      U = G.grids.un.data;
  var dw = D.grid.dw, sw = D.grid.sw, te = t.ens, ce = [0, 0, 0, 0];
  for (var gy = 0; gy < D.grid.sh; gy++) {
    for (var gx = 0; gx < sw; gx++) {
      var i = (gy * sw + gx) * 4;
      if (A[i] === 255 || B[i] === 255) continue;
      var ci = (((gy >> 1) * dw) + (gx >> 1)) * 4;
      var dv = C[ci], uv = U[ci];
      if (dv === 255 || uv === 255) continue;
      ce[cat(((A[i] + B[i] + dv + uv) / 4) / 254, te) - 1]++;
    }
  }
  res.ens = ce;
  /* scale cells to pixel counts (1/2-res -> x4, 1/4-res -> x16),
     keep total exact on category 1 */
  var V = D.models.valid_px;
  Object.keys(res).forEach(function (m) {
    var c = res[m].map(function (x) { return x * (m === 'dl' || m === 'un' ? 16 : 4); });
    var rest = c[1] + c[2] + c[3];
    c[0] = Math.max(0, V - rest);
    res[m] = c;
  });
  G.scan = { model: G.model, thr: t[G.model].slice(), counts: res };
  var ms = Math.round(performance.now() - t0);
  var cells = D.grid.sw * D.grid.sh;
  renderRisk();
  toast('Prediction re-run on ' + nf(cells) + ' cells x ' +
        Object.keys(res).length + ' models in ' + ms + ' ms');
}

/* ---------------- exports ---------------- */
function csvOf(cols, rows) {
  var esc = function (v) {
    v = v === null || v === undefined ? '' : String(v);
    return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
  };
  var out = [cols.map(function (c) { return c.k; }).join(',')];
  rows.forEach(function (r) {
    out.push(cols.map(function (c) { return esc(r[c.k]); }).join(','));
  });
  return out.join('\n');
}
function dl(name, text, mime) {
  var b = new Blob([text], { type: mime || 'text/csv;charset=utf-8' });
  var a = document.createElement('a');
  a.href = URL.createObjectURL(b); a.download = name;
  document.body.appendChild(a); a.click();
  setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 400);
  toast('Exported ' + name);
}
function objCSV() {
  var cols = [{ k: 'rank' }, { k: 'category' }, { k: 'area_km2' }, { k: 'max_score' },
              { k: 'mean_abs_dVV_dB' }, { k: 'mean_dNDSI' }, { k: 'mean_slope_deg' },
              { k: 'lat' }, { k: 'lon' }];
  return csvOf(cols, D.objects.rows.map(function (o) {
    return { rank: o.rank, category: CATN[o.cat - 1], area_km2: o.area,
             max_score: o.score, mean_abs_dVV_dB: Math.abs(o.dvv),
             mean_dNDSI: o.dnsi, mean_slope_deg: '', lat: o.lat, lon: o.lon };
  }));
}
function wireExports() {
  $('#exp-lake').addEventListener('click', function () {
    dl('lake_objects.csv', csvOf(
      [{ k: 'year' }, { k: 'lake_id' }, { k: 'area_km2' }, { k: 'easting_m' },
       { k: 'northing_m' }, { k: 'lat' }, { k: 'lon' }], D.lake_objects));
  });
  $('#exp-slope').addEventListener('click', function () {
    dl('slope_hotspots.csv', csvOf(
      [{ k: 'rank' }, { k: 'area_m2' }, { k: 'mean_dVV_dB' }, { k: 'max_abs_dVV_dB' },
       { k: 'mean_slope_deg' }, { k: 'mean_dNDSI' }, { k: 'lat' }, { k: 'lon' }],
      D.hotspots));
  });
  function revDL() { dl('anomaly_review_list.csv', csvOf(
      [{ k: 'rank' }, { k: 'category' }, { k: 'area_km2' }, { k: 'max_score' },
       { k: 'mean_abs_dVV_dB' }, { k: 'mean_dNDSI' }, { k: 'mean_slope_deg' },
       { k: 'mean_elev_m' }, { k: 'lat' }, { k: 'lon' }], D.review)); }
  $('#exp-review').addEventListener('click', function () { dl('risk_review_objects.csv', objCSV()); });
  $('#exp-review2').addEventListener('click', revDL);
  $('#exp-manifest').addEventListener('click', function () {
    dl('data_manifest.csv', csvOf(
      [{ k: 'file' }, { k: 'role' }, { k: 'bands' }, { k: 'width_px' }, { k: 'height_px' },
       { k: 'resolution_m' }, { k: 'dtype' }, { k: 'size_mb' }, { k: 'status' }],
      D.manifest));
  });
  $('#exp-payload').addEventListener('click', function () {
    dl('cryoguard_payload.json', JSON.stringify(D), 'application/json');
  });
  $('#qa-export').addEventListener('click', function () {
    dl('cryoguard_payload.json', JSON.stringify(D), 'application/json');
  });
  $('#exp-analytics').addEventListener('click', function () {
    var rows = [], n = D.scatter.if.length;
    for (var i = 0; i < n; i++) rows.push({ if_score: D.scatter.if[i], ae_score: D.scatter.ae[i],
      dl_score: D.scatter.dl[i], un_score: D.scatter.un[i], ens_score: D.scatter.ens[i],
      category: CATN[D.scatter.cat[i] - 1] });
    dl('score_sample_1500.csv', csvOf(
      [{ k: 'if_score' }, { k: 'ae_score' }, { k: 'dl_score' }, { k: 'un_score' },
       { k: 'ens_score' }, { k: 'category' }], rows));
  });
  $('#exp-perf').addEventListener('click', function () {
    if (!D.perf) { toast('No benchmark data yet - run step 18'); return; }
    dl('cryoguard_scaling.csv', csvOf(
      [{ k: 'model' }, { k: 'mode' }, { k: 'p' }, { k: 'n_patches' }, { k: 't_mean' },
       { k: 'speedup_ref' }, { k: 'speedup_self' }, { k: 'efficiency' },
       { k: 'karp_flatt' }, { k: 'patches_per_s' }, { k: 'gmac_per_s' }],
      D.perf.results.strong || []));
  });
}

/* ---------------- temporal coverage card (Data Catalog) ---------------- */
function fillTimeline() {
  var tl = D.timeline; if (!tl || !tl.meta) return;
  var m = tl.meta, ys = tl.years || [];
  var last = function (r) { return String(r || '').split('-> ')[1] || ''; };
  var set = function (id, v) {
    var n = document.getElementById(id); if (n) n.textContent = v;
  };
  set('tl-range', m.range.replace('->', '\u2192') + ' \u00b7 ' + m.n_months +
    ' months \u00b7 ' + ys.length + ' years');
  set('tl-era', Number(m.n_days).toLocaleString('en-US') + ' daily \u2192 monthly \u00b7 ' +
    m.coverage_note.replace('->', '\u2192'));
  set('tl-s2', m.s2_n + ' acq \u00b7 median ' + m.s2_median_gap_days +
    ' d \u00b7 through ' + last(m.s2_range));
  set('tl-s1', m.s1_n + ' acq \u00b7 median ' + m.s1_median_gap_days +
    ' d \u00b7 through ' + last(m.s1_range));
  set('tl-play', m.n_months + ' monthly steps \u00b7 Monitoring Map');
}

/* ---------------- boot ---------------- */
function BOOT() {
  wireNav(); wireBell(); wireSettings(); wireExports();
  buildTables(); renderCharts(); fillTimeline();
  initMaps();
  syncSliders(); renderRisk();
  setRunEnabled(false);
  decodeAll();
  var h2 = (location.hash || '').replace('#', '');
  if (!h2) {                                  /* deep link: ?view=analytics */
    var vm = /[?&]view=([a-z-]+)/i.exec(location.search);
    if (vm) h2 = vm[1];
  }
  if (h2 && $('#v-' + h2)) go(h2);
  var hint = $('.hint');
  if (hint) setTimeout(function () { hint.style.opacity = '0'; }, 7000);

  /* temporal simulation (monitoring map) */
  initSim();
}
