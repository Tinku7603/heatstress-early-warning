"""
frontend.py
===========

The dashboard, as a single self-contained HTML string. No build step, no npm,
no bundler -- one file that a judge can open and a maintainer can read.

Deliberate choices:

* **Circles, not polygons.** Ward geometry is still placeholder centroids, so
  drawing filled ward shapes would imply an administrative precision this
  system does not have. Proportional circles are honest about being points.
  When the AMC shapefile lands, swap the source for a polygon layer.
* **The provenance panel is always visible**, not hidden behind an "about"
  link. A dashboard that shows alerts must show its caveats in the same view.
* **Colours follow the HTSI bands**, and the legend states the band cut-offs.
  A colour scale without numbers invites people to read precision into hue.
"""

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ahmedabad Heat Stress Early Warning</title>
<link href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css" rel="stylesheet">
<script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script>
<style>
  :root{
    --bg:#11151c; --panel:#182029; --line:#2a3542; --text:#e6edf3;
    --muted:#8b98a8; --accent:#4da3ff;
    --safe:#2c7bb6; --caution:#a6d96a; --warning:#ffffbf;
    --danger:#fdae61; --extreme:#d7191c;
  }
  *{box-sizing:border-box}
  body{margin:0;font:14px/1.5 ui-sans-serif,system-ui,-apple-system,sans-serif;
       background:var(--bg);color:var(--text);height:100vh;overflow:hidden}
  #app{display:grid;grid-template-columns:minmax(320px,380px) 1fr;height:100vh}
  #side{background:var(--panel);border-right:1px solid var(--line);
        overflow-y:auto;padding:18px}
  #map{height:100vh}
  h1{font-size:17px;margin:0 0 2px}
  h2{font-size:12px;text-transform:uppercase;letter-spacing:.08em;
     color:var(--muted);margin:22px 0 8px;font-weight:600}
  .sub{color:var(--muted);font-size:12px;margin-bottom:14px}
  .row{display:flex;justify-content:space-between;gap:10px;padding:7px 0;
       border-bottom:1px solid var(--line);cursor:pointer}
  .row:hover{background:#1e2733}
  .row .nm{font-weight:600}
  .row .zn{color:var(--muted);font-size:11px}
  .pill{padding:2px 8px;border-radius:20px;font-size:11px;font-weight:700;
        color:#0b0e12;white-space:nowrap;align-self:center}
  .Safe{background:var(--safe);color:#fff}
  .Caution{background:var(--caution)}
  .Warning{background:var(--warning)}
  .Danger{background:var(--danger)}
  .Extreme{background:var(--extreme);color:#fff}
  .missing{background:#3a4450;color:#e6edf3}
  .badges{display:flex;flex-direction:column;align-items:flex-end;gap:4px}
  .official-tag{font-size:10px;font-weight:700;color:#ffd479;
    border:1px solid #4a3a1a;background:#241c10;border-radius:6px;
    padding:3px 6px;text-align:center;max-width:128px;line-height:1.3}
  .official-msg{background:#241c10;border:1px solid #4a3a1a;border-radius:7px;
    padding:10px;font-size:12px;color:#e8d5a8;margin-bottom:8px}
  select,button{background:#0f141a;color:var(--text);border:1px solid var(--line);
                border-radius:6px;padding:7px 10px;font:inherit;width:100%}
  button{cursor:pointer}
  button:hover{border-color:var(--accent)}
  .legend{display:flex;gap:0;margin:8px 0 4px;border-radius:4px;overflow:hidden}
  .legend div{flex:1;height:9px}
  .legend-lbl{display:flex;justify-content:space-between;color:var(--muted);
              font-size:10px}
  .caveat{background:#241c10;border:1px solid #4a3a1a;border-radius:7px;
          padding:11px;font-size:11.5px;color:#e8d5a8;margin-top:10px}
  .caveat b{color:#ffd479}
  .kv{display:flex;justify-content:space-between;font-size:12px;padding:3px 0}
  .kv span:first-child{color:var(--muted)}
  #spark{width:100%;height:110px;margin-top:8px}
  .maplibregl-popup-content{background:var(--panel);color:var(--text);
    border:1px solid var(--line);border-radius:8px;font:12px/1.45 inherit;padding:11px}
  .maplibregl-popup-tip{border-top-color:var(--panel)!important}
  .loading{color:var(--muted);padding:30px 0;text-align:center}
</style>
</head>
<body>
<div id="app">
  <div id="side">
    <h1>Ahmedabad Heat Stress</h1>
    <div class="sub" id="src">loading…</div>

    <select id="day"></select>

    <h2>Wards by thermal stress</h2>
    <div class="legend">
      <div style="background:var(--safe)"></div>
      <div style="background:var(--caution)"></div>
      <div style="background:var(--warning)"></div>
      <div style="background:var(--danger)"></div>
      <div style="background:var(--extreme)"></div>
    </div>
    <div class="legend-lbl"><span>0</span><span>20</span><span>40</span>
      <span>60</span><span>80</span><span>100</span></div>
    <div id="list" class="loading">loading…</div>

    <h2>Official temperature warning</h2>
    <div id="official" class="loading">loading…</div>

    <h2 id="detail-h" style="display:none">Ward detail</h2>
    <div id="detail"></div>

    <h2>Gap vs current AMC rule</h2>
    <div id="gap" class="loading">loading…</div>

    <h2>Provenance</h2>
    <div id="prov" class="loading">loading…</div>
  </div>
  <div id="map"></div>
</div>

<script>
const BANDS = ["Safe","Caution","Warning","Danger","Extreme"];
const COLOR = {Safe:"#2c7bb6",Caution:"#a6d96a",Warning:"#ffffbf",
               Danger:"#fdae61",Extreme:"#d7191c"};
let DAYS = [], WARDS = [], dayIdx = 0, OFFICIAL = null;

const map = new maplibregl.Map({
  container:"map",
  style:"https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
  center:[72.5714,23.0225], zoom:11
});
map.addControl(new maplibregl.NavigationControl(),"top-right");

async function boot(){
  const [fc, wards] = await Promise.all([
    fetch("/api/forecast").then(r=>r.json()),
    fetch("/api/wards").then(r=>r.json())
  ]);
  DAYS = fc.days; WARDS = wards.wards;
  document.getElementById("src").textContent = fc.source;

  const sel = document.getElementById("day");
  sel.innerHTML = DAYS.map((d,i)=>`<option value="${i}">${d.date}</option>`).join("");
  sel.onchange = e => { dayIdx = +e.target.value; render(); };

  map.on("load", () => { addLayer(); render(); });
  if (map.loaded()) { addLayer(); render(); }

  loadGap(); loadProvenance(); loadOfficial();
}

function pointsFor(day){
  const byName = {}; WARDS.forEach(w => byName[w.name] = w);
  return {type:"FeatureCollection", features: day.wards.map(w => {
    const meta = byName[w.ward] || {};
    return {type:"Feature",
      geometry:{type:"Point",coordinates:[meta.lon,meta.lat]},
      properties:{name:w.ward, zone:w.zone, htsi:w.peak_htsi, band:w.band,
                  wbgt:w.peak_wbgt, tmax:w.t_max, hour:w.peak_hour_local,
                  work:w.min_work_fraction, lst:meta.lst_offset_c,
                  advisory:w.advisory,
                  official:w.official_temperature_warning ? "yes" : "no",
                  dataStatus:w.data_status || ""}};
  })};
}

function addLayer(){
  map.addSource("wards",{type:"geojson",data:pointsFor(DAYS[0])});
  map.addLayer({id:"w-fill",type:"circle",source:"wards",paint:{
    "circle-radius":["interpolate",["linear"],["zoom"],10,10,14,26],
    "circle-color":["match",["get","band"],
      "Safe",COLOR.Safe,"Caution",COLOR.Caution,"Warning",COLOR.Warning,
      "Danger",COLOR.Danger,"Extreme",COLOR.Extreme,"#666"],
    "circle-opacity":0.82,
    "circle-stroke-width":1.5,"circle-stroke-color":"#0b0e12"}});

  map.on("click","w-fill", e => {
    const p = e.features[0].properties;
    new maplibregl.Popup({offset:14})
      .setLngLat(e.lngLat)
      .setHTML(`<b>${p.name}</b> &middot; ${p.zone}<br>
        HTSI <b>${(+p.htsi).toFixed(1)}</b> (${p.band})<br>
        WBGT ${(+p.wbgt).toFixed(1)}&deg;C &middot; peak ${(+p.hour).toFixed(0)}:00<br>
        Air max ${(+p.tmax).toFixed(1)}&deg;C &middot; heat island ${(+p.lst)>=0?"+":""}${(+p.lst).toFixed(1)}&deg;C<br>
        Safe outdoor work ${((+p.work)*100).toFixed(0)}% of each hour
        ${p.dataStatus ? `<br><b>${p.dataStatus}</b>` : ""}
        ${p.official==="yes" ? "<br><b>Official temperature warning</b>" : ""}`)
      .addTo(map);
    showWard(p.name);
  });
  map.on("mouseenter","w-fill",()=>map.getCanvas().style.cursor="pointer");
  map.on("mouseleave","w-fill",()=>map.getCanvas().style.cursor="");
}

function wardBadges(w){
  if (w.data_status){
    return `<div class="badges"><div class="pill missing">${w.data_status}</div></div>`;
  }
  const tag = w.official_temperature_warning
    ? `<div class="official-tag">Official temperature warning</div>` : "";
  return `<div class="badges">${tag}
    <div class="pill ${w.band}">${Number(w.peak_htsi).toFixed(0)}</div></div>`;
}

function renderOfficial(){
  const el = document.getElementById("official");
  if (!el || !OFFICIAL || !DAYS.length) return;
  const date = DAYS[dayIdx].date;
  const warnings = (OFFICIAL.warnings || []).filter(w => w.date === date);
  const missing = (OFFICIAL.missing || []).filter(w => w.date === date);
  el.className = "";
  let html = "";
  if (!warnings.length && !missing.length){
    html = `<div class="sub">Is din koi official temperature warning nahi.</div>`;
  }
  if (warnings.length){
    html += `<div class="official-msg">${OFFICIAL.message}</div>`;
    html += warnings.map(w => `
      <div class="row" onclick="showWard('${w.ward}')">
        <div><div class="nm">${w.ward}</div>
          <div class="zn">${w.zone} &middot; ${w.amc_alert}
          &middot; HTSI ${w.peak_htsi}</div></div>
        <div class="official-tag">${OFFICIAL.label}</div>
      </div>`).join("");
  }
  if (missing.length){
    html += missing.map(w => `
      <div class="row" onclick="showWard('${w.ward}')">
        <div><div class="nm">${w.ward}</div><div class="zn">${w.zone}</div></div>
        <div class="pill missing">${OFFICIAL.missing_label}</div>
      </div>`).join("");
  }
  el.innerHTML = html;
}

function render(){
  const day = DAYS[dayIdx];
  if (map.getSource("wards")) map.getSource("wards").setData(pointsFor(day));
  document.getElementById("list").innerHTML = day.wards.map(w=>`
    <div class="row" onclick="showWard('${w.ward}')">
      <div><div class="nm">${w.ward}</div><div class="zn">${w.zone}
        &middot; peak ${w.peak_hour_local.toFixed(0)}:00
        &middot; WBGT ${w.peak_wbgt.toFixed(1)}&deg;C</div></div>
      ${wardBadges(w)}
    </div>`).join("");
  renderOfficial();
}

async function loadOfficial(){
  OFFICIAL = await fetch("/api/official-warnings").then(r=>r.json());
  renderOfficial();
}

async function showWard(name){
  const d = await fetch("/api/ward/"+encodeURIComponent(name)).then(r=>r.json());
  document.getElementById("detail-h").style.display="block";
  const n = d.htsi.length;
  const pts = d.htsi.map((v,i)=>{
    const x = (i/(n-1))*100, y = 100 - (v==null?0:v);
    return `${x},${y}`;
  }).join(" ");
  document.getElementById("detail").innerHTML = `
    <div class="kv"><span>Ward</span><span><b>${d.name}</b> (${d.zone})</span></div>
    <div class="kv"><span>Measured heat island</span>
      <span>${d.lst_offset_c>=0?"+":""}${d.lst_offset_c}&deg;C</span></div>
    <svg id="spark" viewBox="0 0 100 100" preserveAspectRatio="none">
      <line x1="0" y1="40" x2="100" y2="40" stroke="#fdae61" stroke-width="0.4"
            stroke-dasharray="2 2"/>
      <line x1="0" y1="20" x2="100" y2="20" stroke="#d7191c" stroke-width="0.4"
            stroke-dasharray="2 2"/>
      <polyline points="${pts}" fill="none" stroke="#4da3ff" stroke-width="1.4"/>
    </svg>
    <div class="legend-lbl"><span>HTSI over the forecast window</span>
      <span>dashed: Danger 60, Extreme 80</span></div>`;
}

async function loadGap(){
  const g = await fetch("/api/gap").then(r=>r.json());
  const el = document.getElementById("gap");
  el.className = "";
  if (!g.total_disagreements){
    el.innerHTML = `<div class="kv"><span>Disagreements</span><span>none</span></div>
      <div class="sub">On hot dry days the existing dry-bulb rule agrees with
      impact-based forecasting. The divergence appears on humid days.</div>`;
    return;
  }
  el.innerHTML = `
    <div class="kv"><span>HTSI alerts, AMC silent</span>
      <span><b>${g.htsi_alerts_amc_silent}</b></span></div>
    <div class="kv"><span>AMC alerts, HTSI calm</span>
      <span>${g.amc_alerts_htsi_calm}</span></div>
    <div class="sub">AMC triggers on daily maximum air temperature
      (41 / 43 / 45&deg;C). Ward-days where the two disagree are days the
      current rule cannot see.</div>`;
}

async function loadProvenance(){
  const p = await fetch("/api/provenance").then(r=>r.json());
  const el = document.getElementById("prov");
  el.className = "";
  el.innerHTML = `
    <div class="kv"><span>Weather</span><span>${p.weather.grid_resolution_km} km grid</span></div>
    <div class="kv"><span>Heat island</span>
      <span>${p.heat_island.wards_with_measured_lst}/${p.heat_island.wards_total} measured</span></div>
    <div class="kv"><span>Surface&rarr;air ratio</span>
      <span>${p.heat_island.surface_to_air_ratio_day} day /
            ${p.heat_island.surface_to_air_ratio_night} night</span></div>
    <div class="kv"><span>Alert threshold</span>
      <span>HTSI ${p.alerting.htsi_alert_threshold}</span></div>
    <table style="width:100%;font-size:11px;margin:8px 0;border-collapse:collapse">
      <tr style="color:var(--muted)"><td>cut-off</td><td>lead</td>
        <td>extra days</td><td>AMC days missed</td></tr>
      ${p.alerting.calibration_table.map(r=>`
        <tr style="${r.threshold===p.alerting.htsi_alert_threshold
            ? 'color:var(--accent);font-weight:700' : ''}">
          <td>${r.threshold}</td><td>${r.lead_days} d</td>
          <td>${r.days_flagged_pct}%</td><td>${r.real_heat_missed}</td></tr>`).join("")}
    </table>
    <div class="sub" style="font-size:11px">${p.alerting.note}</div>
    <div class="caveat">
      <b>Read before trusting the map.</b><br>
      ${p.heat_island.caveat}
      ${p.geometry.ward_coordinates_are_placeholders
        ? "<br><br><b>Geometry:</b> " + p.geometry.caveat : ""}
      <br><br><b>Not implemented:</b> ${p.not_yet_done[0]}
    </div>`;
}

boot();
</script>
</body>
</html>
"""