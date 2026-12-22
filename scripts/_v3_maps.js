/* ============================================================
   CryoGuard-PK v3 - interactive map engine (2 instances)
   real slippy map: Leaflet + Esri raster tiles (zoom / pan anywhere)
   evidence   : pre-warped EPSG:3857 imageOverlays, NO markers/circles
   playback   : layers cross-fade on year change -> time-lapse feel
   click      : colRowAt() -> live prediction
   ============================================================ */
var FULLMAP = null;
var LAYERON = { lake: true, slope: true, glacier: true, anomaly: false };
var EVK = { glacier: 'snow' };                 /* UI key -> evi.json key */
var TILES = {
  sat: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  ter: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Terrain_Base/MapServer/tile/{z}/{y}/{x}',
  ref: 'https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}'
};
var EVICON = { lake: '#2fa8ff', glacier: '#22e0c8', slope: '#f5a623', anomaly: '#a855f7' };

function eviKey(k) { return EVK[k] || k; }

/* ---------- evidence state (shared by both maps + the simulation) -------- */
function eviYear() {                       /* null = whole 2020-2026 window */
  if (typeof SIM !== 'undefined' && SIM.key) return Number(SIM.key.slice(0, 4));
  if (typeof SIM !== 'undefined' && SIM.year && SIM.year !== 'all') return Number(SIM.year);
  return null;
}
function evidenceURL(kind) {
  var E = D.evi; if (!E) return '';
  if (kind === 'slope') return E.layers.slope || '';   /* S1 GRD 2020->2022 */
  var k = eviKey(kind), y = eviYear();
  if (SIM.mode === 'change') {
    if (y === null) return E.change[k]['all'] || '';
    if (y <= 2020) return '';                          /* baseline: no Y-1 */
    return E.change[k][String(y)] || '';
  }
  var yy = y === null ? 2026 : y;                      /* extent + all -> latest */
  return (E.layers[k] && E.layers[k][String(yy)]) || '';
}
function eviPeriod() {
  var y = eviYear();
  if (SIM.mode === 'change')
    return y === null ? '2020\u21922026'
 : (y <= 2020 ? 'baseline' : (y - 1) + '\u2192' + y);
  return y === null ? '2026 latest' : String(y);
}
function syncEviButtons() {
  $$('.sg[data-evi]').forEach(function (b) {
    b.classList.toggle('on', b.dataset.evi === SIM.mode);
  });
}
function setEviMode(m) {
  if (SIM.mode === m) return;
  SIM.mode = m;
  syncEviButtons();
  if (typeof renderEvidence === 'function') renderEvidence();
  else G.maps.forEach(function (m2) { m2.showEvidence(); });
}
function applyLayers() {
  G.maps.forEach(function (m) { m.showEvidence(); });
  $$('.lyr[data-ov]').forEach(function (l) {
    l.classList.toggle('off', !LAYERON[l.dataset.ov]);
  });
  $$('.chip[data-simov]').forEach(function (c) {
    c.classList.toggle('on', !!LAYERON[c.dataset.simov]);
  });
}
function syncLayer(M, k, on) { LAYERON[k] = on; applyLayers(); }

/* ============================================================ */
function MapEngine(root, full) {
  var M = this;
  M.root = root;
  M.full = !!full;
  M.card = $('.pcard', root);
  M.ov = {};
  M.anomL = null;

  M.map = L.map($('.lmc', root), {
    zoomControl: false, attributionControl: false, keyboard: false,
    zoomSnap: 0.5, wheelPxPerZoomLevel: 110,
    minZoom: 3, maxZoom: 17, fadeAnimation: true, zoomAnimation: true
  });
  M.map.createPane('evi').style.zIndex = 410;
  M.map.createPane('aoip').style.zIndex = 415;
  M.map.createPane('anom').style.zIndex = 420;
  ['evi', 'aoip', 'anom'].forEach(function (p) {
    M.map.getPane(p).style.pointerEvents = 'none';
  });

  /* ---------- base rasters (per map: a tile layer lives in one map only) -- */
  M.tiles = {
    sat: L.tileLayer(TILES.sat, { maxZoom: 18, maxNativeZoom: 19 }),
    ter: L.tileLayer(TILES.ter, { maxZoom: 17, maxNativeZoom: 13 }),
    ref: L.tileLayer(TILES.ref, { maxZoom: 18, maxNativeZoom: 19, opacity: 0.88 })
  };
  M.baseOn = [];
  M.setBase = function (mode) {
    M.baseOn.forEach(function (l) { if (M.map.hasLayer(l)) M.map.removeLayer(l); });
    M.baseOn = mode === 'ter' ? [M.tiles.ter]
             : mode === 'hyb' ? [M.tiles.sat, M.tiles.ref]
             : [M.tiles.sat];
    M.baseOn.forEach(function (l) { M.map.addLayer(l); });
  };
  M.setBase('sat');

  /* ---------- evidence overlays: two slots per layer = cross-fade -------- */
  function mkLayer() {
    return L.imageOverlay(D.evi.layers.slope, D.evi.bounds,
      { pane: 'evi', interactive: false, opacity: 0 });
  }
  M.evLayer = function (k) {
    if (!M.ov[k]) { M.ov[k] = [mkLayer(), mkLayer()]; M.ov[k][0]._cgVis = false; M.ov[k][1]._cgVis = false; }
    return M.ov[k];
  };
  M.fadeTo = function (pair, url, on) {
    var map = M.map, i;
    if (!on || !url) {
      for (i = 0; i < 2; i++) {
        pair[i]._cgVis = false;
        if (map.hasLayer(pair[i])) map.removeLayer(pair[i]);
      }
      return;
    }
    var vis = pair[0]._cgVis ? pair[0] : (pair[1]._cgVis ? pair[1] : null);
    var hid = vis === pair[0] ? pair[1] : pair[0];
    if (vis && vis._url === url) {          /* unchanged: just make sure it shows */
      if (!map.hasLayer(vis)) { map.addLayer(vis); vis.setOpacity(1); }
      return;
    }
    hid.setUrl(url);
    if (!map.hasLayer(hid)) map.addLayer(hid);
    if (hid._image) void hid._image.offsetHeight;   /* flush -> animate from 0 */
    hid.setOpacity(1);
    hid._cgVis = true;
    if (vis) { vis.setOpacity(0); vis._cgVis = false; }
  };

  M.showEvidence = function () {
    if (!D.evi) return;
    ['lake', 'glacier', 'slope'].forEach(function (k) {
      var url = evidenceURL(k);
      M.fadeTo(M.evLayer(k), url, LAYERON[k] && !!url);
    });
    if (LAYERON.anomaly) M.renderAnomaly();
    else if (M.anomL && M.map.hasLayer(M.anomL)) M.map.removeLayer(M.anomL);
    M.legend();
    M.stamp();
  };

  /* ---------- study-area outline + corner anchors (no data circles) ------ */
  M.aoi = L.polygon(D.geo.corners.map(function (c) { return [c.lat, c.lon]; }), {
    pane: 'aoip', interactive: false, color: '#ffffff', weight: 1.3,
    fillColor: '#22e0c8', fillOpacity: 0.04, className: 'aoiline'
  }).addTo(M.map);
  D.geo.corners.forEach(function (c) {
    var lab = M.full ? '<b class="cl ' + c.name + '">' + c.name + '  ' +
      c.lat.toFixed(4) + '\u00b0N  ' + c.lon.toFixed(4) + '\u00b0E</b>' : '';
    L.marker([c.lat, c.lon], {
      interactive: false, keyboard: false, zIndexOffset: 600,
      icon: L.divIcon({ className: 'aoidot', html: '<i class="cn"></i>' + lab,
                        iconSize: [0, 0], iconAnchor: [0, 0] })
    }).addTo(M.map);
  });
  if (!M.full && D.evi && D.evi.hunza) {
    L.marker(D.evi.hunza, {
      interactive: false, zIndexOffset: 500,
      icon: L.divIcon({ className: 'hunzalab', html: '<i></i>Hunza',
                        iconSize: [0, 0], iconAnchor: [0, 0] })
    }).addTo(M.map);
  }

  /* ---------- framing / scale ------------------------------------------- */
  M.fit = function () {
    if (!M.laid) { M.map.fitBounds(M.aoi.getBounds(), { padding: [7, 7], animate: false }); M.laid = true; }
    else M.map.fitBounds(M.aoi.getBounds(), { padding: [7, 7], animate: true });
  };
  M.scaleBar = function () {
    var bar = $('.sbar .bar', root); if (!bar || !M.map) return;
    var z = M.map.getZoom(), lat = M.map.getCenter().lat;
    var mpp = 156543.03392 * Math.cos(lat * Math.PI / 180) / Math.pow(2, z);
    var meters = mpp * 148;
    var nice = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000].reduce(function (a, b) {
      return Math.abs(b - meters / 1000) < Math.abs(a - meters / 1000) ? b : a;
    });
    var wpx = Math.max(56, Math.min(210, Math.round(148 * (nice * 1000 / meters))));
    bar.style.width = wpx + 'px';
    var nn = $('.sbar .nn', root); if (nn) nn.style.width = wpx + 'px';
    var spans = $$('.sbar .nn span', root);
    if (spans.length === 4) {
      var lab = function (v) { return nice < 1 ? Math.round(v * 1000) + ' m' : (Math.round(v * 10) / 10) + ' km'; };
      spans[0].textContent = '0'; spans[1].textContent = lab(nice / 3);
      spans[2].textContent = lab(nice * 2 / 3); spans[3].textContent = lab(nice);
    }
  };

  /* ---------- legend + time-lapse stamp ---------------------------------- */
  M.legend = function () {
    var lgd = $('.lgd', root); if (!lgd) return;
    var per = eviPeriod(), ch = SIM.mode === 'change';
    var gradLake = 'linear-gradient(90deg,#2fa8ff 50%,#ef4444 50%)';
    var gradSnow = 'linear-gradient(90deg,#22e0c8 50%,#ef4444 50%)';
    var rows = ch
      ? [[gradLake, 'Lake ' + per + ' gain/loss'],
         [gradSnow, 'Ice &amp; Snow ' + per + ' gain/loss'],
         ['#f5a623', 'Slope unit (S1 2020&ndash;2022)'],
         ['#a855f7', 'Anomaly cat &ge;3']]
      : [['#2fa8ff', 'Lake ' + per],
         ['#22e0c8', 'Ice &amp; Snow ' + per],
         ['#f5a623', 'Slope unit (S1 2020&ndash;2022)'],
         ['#a855f7', 'Anomaly cat &ge;3']];
    lgd.innerHTML = rows.map(function (r) {
      return '<div class="l"><i style="background:' + r[0] + '"></i>' + r[1] + '</div>';
    }).join('') +
      '<div class="l at">&copy; Esri &middot; Maxar &middot; Earthstar Geographics</div>';
    $$('.lyr', root).forEach(function (l) {
      var k = l.dataset.ov, txt;
      if (k === 'anomaly') txt = 'Anomaly (cat \u22653)';
      else if (k === 'slope') txt = 'Slope unit (GRD)';
      else txt = (k === 'glacier' ? 'Ice & Snow ' : 'Lake ') + per;
      l.innerHTML = '<i style="background:' + EVICON[k] + '"></i> ' + txt;
    });
  };
  M.stamp = function () {
    var st = $('.mstamp', root); if (!st) return;
    var y = eviYear(), ch = SIM.mode === 'change', txt;
    if (ch) txt = y === null ? '\u0394 2020 \u2192 2026'
 : (y <= 2020 ? 'baseline 2020' : '\u0394 ' + (y - 1) + ' \u2192 ' + y);
    else {
      var yy = String(y === null ? 2026 : y);
      var s = D.evi.stats.years[yy];
      txt = 'S2 \u00b7 ' + (s ? s.date : yy) + (y === null ? ' (latest)' : '');
    }
    st.textContent = txt;
    st.classList.add('on');
  };

  /* ---------- prediction card -------------------------------------------- */
  M.show = function (lx, ly, ll) {
    var lon = ll.lng !== undefined ? ll.lng : ll.lon;
    var cr = colRowAt(ll.lat, lon);
    var p = cr ? predict(cr.col, cr.row)
 : { col: -1, row: -1, ready: G.ready, valid: false };
    M.card.innerHTML = '<div class="pch">' +
      '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
      'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">' +
      '<circle cx="12" cy="12" r="7.5"/><circle cx="12" cy="12" r="3"/></svg>' +
      'Live Prediction<button class="pcx">&times;</button></div>' + pcardHTML(p);
    M.card.classList.add('on');
    var w = M.card.offsetWidth || 262, h = M.card.offsetHeight || 240;
    M.card.style.left = Math.max(8, Math.min(root.clientWidth - w - 8, lx + 16)) + 'px';
    M.card.style.top = Math.max(8, Math.min(root.clientHeight - h - 8, ly + 14)) + 'px';
    var cx = $('.pcx', M.card);
    if (cx) cx.onclick = function () { M.card.classList.remove('on'); };
    var hn = $('.hint', root); if (hn) hn.style.opacity = '0';
  };
  M.focus = function (col, row) {            /* review row -> locate + predict */
    var ll = latlon(col, row);
    M.map.setView([ll.lat, ll.lon], Math.max(M.map.getZoom(), 14.5), { animate: true });
    M.card.classList.remove('on');
    setTimeout(function () {
      var cp = M.map.latLngToContainerPoint([ll.lat, ll.lon]);
      M.show(cp.x, cp.y, ll);
    }, 340);
  };

  /* ---------- anomaly overlay (live grids -> 3857 canvas) ---------------- */
  M.renderAnomaly = function () {
    if (!G.ready || !D.evi) return;
    var aff = D.evi.aff, sz = D.evi.size;
    var m = G.model;
    var isQ = (m === 'dl' || m === 'un');
    var sw = isQ ? D.grid.dw : D.grid.sw;
    var sh = isQ ? D.grid.dh : D.grid.sh;
    var off = document.createElement('canvas');
    off.width = sw; off.height = sh;
    var g = off.getContext('2d');
    var img = g.createImageData(sw, sh), o = img.data;
    var t = G.thr[m];
    function paint(i, sc) {
      if (sc >= t[2]) { o[i] = 168; o[i + 1] = 85; o[i + 2] = 247; o[i + 3] = 225; }
      else if (sc >= t[1]) { o[i] = 239; o[i + 1] = 68; o[i + 2] = 68; o[i + 3] = 165; }
    }
    if (m === 'dl' || m === 'un') {
      var qsrc = G.grids[m].data;
      for (var i = 0; i < img.data.length; i += 4) {
        var vd = qsrc[i];
        if (vd === 255) continue;
        paint(i, vd / 254);
      }
    } else if (m === 'ens') {
      /* mean(IF, AE, deep-CNN, ResU-Net); one DL/UN cell = 2x2 half-res */
      var A = G.grids.if.data, B = G.grids.ae.data, C = G.grids.dl.data,
          U = G.grids.un.data;
      var dw = D.grid.dw;
      for (var yy = 0; yy < sh; yy++) {
        for (var xx = 0; xx < sw; xx++) {
          var ei = (yy * sw + xx) * 4;
          if (A[ei] === 255 || B[ei] === 255) continue;
          var ci = (((yy >> 1) * dw) + (xx >> 1)) * 4;
          var dv = C[ci], uv = U[ci];
          if (dv === 255 || uv === 255) continue;
          paint(ei, ((A[ei] + B[ei] + dv + uv) / 4) / 254);
        }
      }
    } else {
      var src = (m === 'ae' ? G.grids.ae.data : G.grids.if.data);
      for (var j = 0; j < img.data.length; j += 4) {
        var v = src[j];
        if (v === 255) continue;
        paint(j, v / 254);
      }
    }
    g.putImageData(img, 0, 0);
    var dst = document.createElement('canvas');
    dst.width = sz[0]; dst.height = sz[1];
    var cg = dst.getContext('2d');
    cg.imageSmoothingEnabled = true;
    /* source grid -> grid px (x2 half-res / x4 quarter-res) -> 3857 via affine */
    var k = isQ ? 4 : 2;
    cg.setTransform(k * aff[0], k * aff[3], k * aff[1], k * aff[4], aff[2], aff[5]);
    cg.drawImage(off, 0, 0);
    var url = dst.toDataURL('image/png');
    if (!M.anomL) {
      M.anomL = L.imageOverlay(url, D.evi.bounds,
        { pane: 'anom', interactive: false, opacity: 0.95 });
    } else M.anomL.setUrl(url);
    if (!M.map.hasLayer(M.anomL)) M.map.addLayer(M.anomL);
  };

  /* ---------- interaction ------------------------------------------------ */
  M.map.on('click', function (e) { M.show(e.containerPoint.x, e.containerPoint.y, e.latlng); });
  M.map.on('mousemove', function (e) {
    var co = $('.mcoord', root);
    if (co) { co.style.display = 'block';
      co.textContent = f(e.latlng.lat, 4) + '\u00b0N  ' + f(e.latlng.lng, 4) + '\u00b0E'; }
  });
  M.map.on('mouseout', function () {
    var co = $('.mcoord', root); if (co) co.style.display = 'none';
  });
  M.map.on('zoomend moveend', function () { M.scaleBar(); });

  $$('.zb[data-z]', root).forEach(function (b) {
    b.addEventListener('click', function () {
      var k = b.dataset.z;
      if (k === 'in') M.map.zoomIn();
      else if (k === 'out') M.map.zoomOut();
      else { M.fit(); M.card.classList.remove('on'); }
    });
  });
  $$('.lyr', root).forEach(function (l) {
    l.addEventListener('click', function () {
      var k = l.dataset.ov;
      LAYERON[k] = !LAYERON[k];
      applyLayers();
    });
  });
  var view = root.closest('.view') || document;
  $$('.sg[data-mode]', view).forEach(function (b) {
    b.addEventListener('click', function () {
      $$('.sg[data-mode]', view).forEach(function (x) { x.classList.remove('on'); });
      b.classList.add('on');
      M.setBase(b.dataset.mode);
    });
  });
  $$('.sg[data-evi]', view).forEach(function (b) {
    b.addEventListener('click', function () { setEviMode(b.dataset.evi); });
  });

  M.ensure = function () { M.map.invalidateSize({ animate: false }); M.scaleBar(); };

  /* first paint */
  M.fit();
  M.scaleBar();
  M.showEvidence();
  if (window.ResizeObserver) {
    new ResizeObserver(function () { M.map.invalidateSize({ animate: false }); }).observe(root);
  }
}

function renderAnomalyAll() { G.maps.forEach(function (m) { m.renderAnomaly(); }); }
function markAnomalyDirty() { renderAnomalyAll(); }

/* temporal simulation lives in _v3_sim.js (83-month real timeline) */

function initMaps() {
  ['map-ov', 'map-full'].forEach(function (id) {
    var root = document.getElementById(id);
    if (!root) return;
    var m = new MapEngine(root, id === 'map-full');
    G.maps.push(m);
    if (id === 'map-full') FULLMAP = m;
  });
  syncEviButtons();
  applyLayers();
  document.addEventListener('cg:focus', function (e) {
    go('map');
    setTimeout(function () { FULLMAP.focus(e.detail.col, e.detail.row); }, 90);
  });
}
