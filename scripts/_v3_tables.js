/* ============================================================
   CryoGuard-PK v3 - data tables (sortable, filterable, real rows)
   ============================================================ */
function renderTable(host, cols, rows, opts) {
  opts = opts || {};
  host._cols = cols; host._base = rows; host._opts = opts;
  if (!host._sort && opts.sortBy !== undefined)
    host._sort = { i: opts.sortBy, dir: opts.sortDir || 1 };
  if (!host._wired) {
    host._wired = true;
    host.addEventListener('click', function (e) {
      var th = e.target.closest('th');
      if (th) {
        var i = +th.dataset.i;
        if (host._sort && host._sort.i === i) host._sort.dir *= -1;
        else host._sort = { i: i, dir: 1 };
        drawTable(host); return;
      }
      var tr = e.target.closest('tbody tr');
      if (tr && opts.onRow) opts.onRow(host._view[+tr.dataset.i]);
    });
  }
  drawTable(host);
}
function drawTable(host) {
  var cols = host._cols;
  var rows = host._base;
  if (host._filter) rows = rows.filter(host._filter);
  if (host._sort) {
    var k = cols[host._sort.i].k, dir = host._sort.dir;
    rows = rows.slice().sort(function (a, b) {
      var x = a[k], y = b[k];
      if (typeof x === 'number' && typeof y === 'number') return (x - y) * dir;
      return String(x).localeCompare(String(y)) * dir;
    });
  }
  host._view = rows;
  var h = '<table class="tbl"><thead><tr>';
  cols.forEach(function (c, i) {
    var on = host._sort && host._sort.i === i;
    h += '<th data-i="' + i + '"' + (c.num ? ' class="num' + (on ? ' srt' : '') + '"' :
         (on ? ' class="srt"' : '')) + '>' + c.t +
         '<span class="ar">' + (on ? (host._sort.dir > 0 ? '&#9650;' : '&#9660;') : '&#9660;') +
         '</span></th>';
  });
  h += '</tr></thead><tbody>';
  rows.forEach(function (r, i) {
    h += '<tr data-i="' + i + '">';
    cols.forEach(function (c) {
      var v = r[c.k], s;
      if (c.html) s = c.html(v, r);
      else if (c.f) s = c.f(v, r);
      else s = v;
      h += '<td' + (c.num ? ' class="num"' : (c.wrap ? ' class="wrp"' : '')) + '>' + s + '</td>';
    });
    h += '</tr>';
  });
  h += '</tbody></table>';
  host.innerHTML = h;
  var cid = host._opts.countId;
  if (cid) { var ce = document.getElementById(cid); if (ce) ce.textContent = nf(rows.length); }
}

function buildTables() {
  /* ---- lake inventory ---- */
  var lcols = [
    { k: 'year', t: 'Year', num: 1 },
    { k: 'lake_id', t: 'Lake ID', num: 1 },
    { k: 'area_km2', t: 'Area km&sup2;', num: 1, f: function (v) { return f(v, 3); } },
    { k: 'lat', t: 'Lat', num: 1, f: function (v) { return f(v, 4); } },
    { k: 'lon', t: 'Lon', num: 1, f: function (v) { return f(v, 4); } }
  ];
  var lakeRows = D.lake_objects.slice().sort(function (a, b) {
    return b.year - a.year || b.area_m2 - a.area_m2;
  });
  renderTable($('#tbl-lake'), lcols, lakeRows, { sortBy: 0, sortDir: -1 });
  $('#lakecnt').textContent = nf(D.lake_objects.length) + ' objects';

  /* ---- slope hotspots ---- */
  var scols = [
    { k: 'rank', t: '#', num: 1 },
    { k: 'km2', t: 'Area km&sup2;', num: 1, f: function (v) { return f(v, 3); } },
    { k: 'mean_dVV_dB', t: 'Mean &Delta;VV dB', num: 1, f: function (v) { return f(v, 2); } },
    { k: 'max_abs_dVV_dB', t: 'Max |&Delta;VV|', num: 1, f: function (v) { return f(v, 2); } },
    { k: 'mean_slope_deg', t: 'Slope &deg;', num: 1, f: function (v) { return f(v, 1); } },
    { k: 'mean_dNDSI', t: '&Delta;NDSI', num: 1, f: function (v) { return f(v, 3); } },
    { k: 'lat', t: 'Lat', num: 1, f: function (v) { return f(v, 4); } },
    { k: 'lon', t: 'Lon', num: 1, f: function (v) { return f(v, 4); } }
  ];
  var srows = D.hotspots.map(function (h) {
    return Object.assign({ km2: h.area_m2 / 1e6 }, h);
  });
  renderTable($('#tbl-slope'), scols, srows, { sortBy: 0 });
  $('#hotcnt').textContent = nf(D.hotspots.length) + ' units';

  /* ---- risk review (728 objects) ---- */
  var rcols = [
    { k: 'rank', t: '#', num: 1 },
    { k: 'cat', t: 'Category', html: function (v) {
        return '<span class="cat c' + v + '"><i></i>' + CATN[v - 1] + '</span>'; } },
    { k: 'area', t: 'Area km&sup2;', num: 1, f: function (v) { return f(v, 3); } },
    { k: 'score', t: 'Peak score', num: 1, f: function (v) { return f(v, 4); } },
    { k: 'dvv', t: 'Mean &Delta;VV dB', num: 1, f: function (v) { return f(v, 2); } },
    { k: 'dnsi', t: '&Delta;NDSI', num: 1, f: function (v) { return f(v, 3); } },
    { k: 'lat', t: 'Lat', num: 1, f: function (v) { return f(v, 4); } },
    { k: 'lon', t: 'Lon', num: 1, f: function (v) { return f(v, 4); } }
  ];
  var revHost = $('#tbl-review');
  renderTable(revHost, rcols, D.objects.rows, {
    sortBy: 0, countId: 'rev-shown',
    onRow: function (r) {
      if (!r) return;
      document.dispatchEvent(new CustomEvent('cg:focus', { detail: { col: r.col, row: r.row } }));
    }
  });
  /* filter chips + search */
  var catF = 0, q = '';
  function applyRev() {
    revHost._filter = function (r) {
      if (catF && r.cat !== catF) return false;
      if (!q) return true;
      return (r.rank + ' ' + r.lat + ' ' + r.lon + ' ' + r.score + ' ' + r.area + ' ' +
              CATN[r.cat - 1]).toLowerCase().indexOf(q) >= 0;
    };
    drawTable(revHost);
  }
  $$('#rev-chips .chip').forEach(function (c) {
    c.addEventListener('click', function () {
      $$('#rev-chips .chip').forEach(function (x) { x.classList.remove('on'); });
      c.classList.add('on'); catF = +c.dataset.cat; applyRev();
    });
  });
  $('#rev-q').addEventListener('input', function () {
    q = this.value.trim().toLowerCase(); applyRev();
  });

  /* ---- manifest ---- */
  var mcols = [
    { k: 'file', t: 'File' },
    { k: 'role', t: 'Role' },
    { k: 'bands', t: 'Bands', num: 1 },
    { k: 'resolution_m', t: 'Resolution', num: 1, f: function (v) {
        if (!v) return '<span title="native geographic CRS - not reprojected">&mdash;</span>';
        return v < 1 ? v + '&deg;' : v + ' m'; } },
    { k: 'size_mb', t: 'Size MB', num: 1, f: function (v) { return f(v, 1); } },
    { k: 'status', t: 'Status', html: function (v) {
        return '<span class="cat c1"><i></i>' + v + '</span>'; } }
  ];
  renderTable($('#tbl-manifest'), mcols, D.manifest, { sortBy: 0 });
  $('#man-cnt').textContent = nf(D.manifest.length) + ' files';

  /* ---- scenes (year is carried by acquisition_date; keeps quality flag uncut) ---- */
  var ccols = [
    { k: 'sensor', t: 'Sensor' },
    { k: 'acquisition_date', t: 'Acquisition' },
    { k: 'cloud_pct', t: 'Cloud %', num: 1, f: function (v) { return f(v, 2); } },
    { k: 'quality_flag', t: 'Quality flag', wrap: 1 }
  ];
  renderTable($('#tbl-scenes'), ccols, D.scenes, { sortBy: 0 });
}
