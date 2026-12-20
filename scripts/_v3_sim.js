/* ============================================================
   CryoGuard-PK v3 - temporal simulation (Monitoring Map)
   - 83 real ERA5 months  (D.monthly_climate, 2020-01 .. 2026-11)
   - 7 annual S2 epochs   (D.evi.layers / D.evi.change, 2020..2026)
   playback cross-fades the Leaflet overlays -> time-lapse feel
   NO circle markers: georectified image overlays only
   ============================================================ */
var SIM = { year: 'all', month: 0, key: null, mode: 'change', playing: false, timer: null };

function tlMonths() { return (D.monthly_climate || []).slice(); }
function tlYears() { return (D.timeline && D.timeline.years) || []; }
function keyLabel(k) {
  var p = k.split('-');
  return ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][+p[1] - 1] + ' ' + p[0];
}
function monthByKey(k) {
  var ms = tlMonths();
  for (var i = 0; i < ms.length; i++) if (ms[i].key === k) return ms[i];
  return null;
}
function pad2(v) { return v.length < 2 ? '0' + v : String(v); }

/* ---------- live readout under the timeline --------------------------- */
function readout() {
  var E = D.evi, out;
  if (SIM.key) {
    var mo = monthByKey(SIM.key);
    if (mo) {
      out = '<b class="k">' + mo.month_name + ' ' + mo.y + '</b> &middot; T ' +
            f(mo.temp_c, 1) + ' \u00b0C &middot; ' + f(mo.precip_mm, 0) + ' mm &middot; S2 ' +
            mo.s2 + ' / S1 ' + mo.s1 + ' acq &middot; cloud ' + f(mo.cloud_pct, 0) + '%' +
            (mo.partial ? ' &middot; partial month' : '');
    }
  } else if (typeof SIM.year === 'string' && SIM.year !== 'all' && E) {
    var yy = String(SIM.year);
    var st = E.stats.years[yy];
    if (SIM.mode === 'change') {
      var g = E.stats.yoy[yy];
      out = (yy === '2020' || !g)
        ? '<b class="k">baseline 2020</b> &middot; start of the record &middot; S2 ' + (st ? st.date : yy)
        : '<b class="k">' + (+yy - 1) + ' \u2192 ' + yy + '</b> &middot; lakes ' +
          signed(g.lake.net_km2, 3) + ' km\u00b2 &middot; ice &amp; snow ' +
          signed(g.snow.net_km2, 1) + ' km\u00b2 &middot; S2 ' + (st ? st.date : yy);
    } else {
      out = '<b class="k">' + yy + ' extent</b> &middot; lakes ' +
            f(st ? st.lake_km2 : 0, 3) + ' km\u00b2 &middot; ice &amp; snow ' +
            f(st ? st.snow_km2 : 0, 1) + ' km\u00b2 &middot; S2 ' +
            (st ? st.date : yy) + ' &middot; clear ' + f(st ? st.clear_pct : 0, 0) + '%';
    }
  } else if (E) {
    var a = E.stats.years['2020'], b = E.stats.years['2026'];
    out = '<b class="k">2020 \u2192 2026</b> &middot; lakes ' +
          signed(b.lake_km2 - a.lake_km2, 3) + ' km\u00b2 &middot; ice &amp; snow ' +
          signed(b.snow_km2 - a.snow_km2, 1) + ' km\u00b2 &middot; 7 annual S2 epochs';
  } else {
    out = '<b class="k">Reading the layers</b> \u2014 pick a year (evidence epoch) or a month (climate).';
  }
  return out;
}

/* ---------- render = the time-lapse ----------------------------------- */
function renderEvidence() {
  G.maps.forEach(function (m) { m.showEvidence(); });
  var r = $('#sim-read');
  if (r) r.innerHTML = readout();
}

/* ---------- layer chips (global, no markers) -------------------------- */
function bindChips() {
  $$('.chip[data-simov]').forEach(function (c) {
    c.addEventListener('click', function () {
      LAYERON[c.dataset.simov] = !LAYERON[c.dataset.simov];
      applyLayers();
    });
  });
}

/* ---------- timeline strip -------------------------------------------- */
function chipsUpdate() {
  var el = $('#sim-clim'); if (!el) return;
  var ms = tlMonths(), mx = 0, i;
  for (i = 0; i < ms.length; i++) if (ms[i].precip_mm > mx) mx = ms[i].precip_mm;
  el.innerHTML = ms.map(function (m, idx) {
    var h = Math.max(3, Math.round(22 * m.precip_mm / (mx || 1)));
    return '<i style="height:' + h + 'px"' + (m.key === SIM.key ? ' class="on"' : '') +
           ' data-i="' + idx + '" title="' + m.month_name + ' ' + m.y + ' \u00b7 ' +
           f(m.precip_mm, 0) + ' mm"></i>';
  }).join('');
  $$('#sim-clim i').forEach(function (b) {
    b.addEventListener('click', function () { pick(+b.dataset.i); });
  });
}
function playPause() {
  SIM.playing = !SIM.playing;
  var b = $('#sim-play'); if (b) b.textContent = SIM.playing ? 'Pause' : 'Play';
  if (SIM.playing) SIM.timer = setInterval(step, 340);
  else { clearInterval(SIM.timer); SIM.timer = null; }
}
function curIndex() {
  var ms = tlMonths();
  for (var i = 0; i < ms.length; i++) if (ms[i].key === SIM.key) return i;
  return -1;
}
function step() {
  var n = tlMonths().length; if (!n) return;
  var i = curIndex();
  pick(i < 0 || i === n - 1 ? 0 : i + 1);
}
function pick(i) {
  var ms = tlMonths(); if (!ms.length) return;
  i = ((i % ms.length) + ms.length) % ms.length;
  var mo = ms[i];
  SIM.key = mo.key;
  SIM.year = String(mo.y);
  var ys = $('#sim-year'); if (ys) ys.value = SIM.year;
  var sm = $('#sim-month'); if (sm) sm.value = String(mo.m);
  chipsUpdate();
  renderEvidence();
}
function autoMode() {           /* year scope -> extent, whole window -> change */
  var want = (SIM.year === 'all' || !SIM.year) ? 'change' : 'extent';
  if (SIM.mode !== want) { SIM.mode = want; syncEviButtons(); }
}
function syncKeyFromSelects() {
  var mv = $('#sim-month') ? $('#sim-month').value : '0';
  if (mv === '0' || SIM.year === 'all') SIM.key = null;
  else SIM.key = SIM.year + '-' + pad2(mv);
}

/* ---------- boot ------------------------------------------------------- */
function initSim() {
  if (!$('#sim-clim')) return;

  var ys = $('#sim-year');
  if (ys && ys.options.length <= 1) {          /* fill 2020 .. 2026 */
    tlYears().forEach(function (y) {
      var o = document.createElement('option');
      o.value = String(y.y); o.textContent = String(y.y);
      ys.appendChild(o);
    });
  }

  chipsUpdate();
  renderEvidence();

  $('#sim-play').addEventListener('click', playPause);
  $('#sim-prev').addEventListener('click', function () {
    var n = tlMonths().length; if (!n) return;
    var i = curIndex(); pick(i <= 0 ? n - 1 : i - 1);
  });
  $('#sim-next').addEventListener('click', function () {
    var n = tlMonths().length; if (!n) return;
    var i = curIndex(); pick(i < 0 || i === n - 1 ? 0 : i + 1);
  });
  $('#sim-year').addEventListener('change', function () {
    SIM.year = this.value;
    syncKeyFromSelects();
    autoMode();
    chipsUpdate();
    renderEvidence();
  });
  $('#sim-month').addEventListener('change', function () {
    if (this.value !== '0' && SIM.year === 'all') {   /* a month needs a year */
      var ys2 = tlYears();
      if (ys2.length) {
        SIM.year = String(ys2[ys2.length - 1].y);
        var yEl = $('#sim-year'); if (yEl) yEl.value = SIM.year;
      }
    }
    syncKeyFromSelects();
    chipsUpdate();
    renderEvidence();
  });
  bindChips();
}
