/* ==========================================================================
   script.js — Parcel frontend logic

   Two modes, automatically detected:
     LIVE  — POST /api/predict reaches the Flask backend, which runs the
             real pretrained RandomForest pipeline (model/house_price_model.pkl).
     DEMO  — no backend reachable (e.g. you opened this HTML file directly,
             or you're previewing it without `python app.py` running). In
             that case we fall back to a small linear model whose weights
             were fit on the SAME engineered features and are embedded
             below, so the page is never dead on arrival. It's clearly
             weaker than the real model and the UI labels it as such.
   ========================================================================== */

// ---- Linear demo weights (mirrors model/linear_weights.json) -----------
// Fit once during training (see train_model.py, step 8) on the same
// scaled + engineered feature space as the real RandomForest. This is
// intentionally a much simpler model — it exists purely so the UI has
// something to show without a running server.
const DEMO_WEIGHTS = {
  feature_order: [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
    "rooms_per_household", "bedrooms_per_room", "population_per_household",
    "ocean_proximity_<1H OCEAN", "ocean_proximity_INLAND",
    "ocean_proximity_ISLAND", "ocean_proximity_NEAR BAY", "ocean_proximity_NEAR OCEAN",
  ],
  coefficients: [
    -56046.339, -56657.8288, 13931.5694, 7996.063, 322.8038, -46114.1637,
    42894.5071, 78265.1599, 7278.0069, 16859.1862, 913.388,
    -17551.7251, -51777.5783, 105745.0666, -22255.1016, -14160.6617,
  ],
  intercept: 235539.022,
  numeric_features: [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
    "rooms_per_household", "bedrooms_per_room", "population_per_household",
  ],
  scaler_mean: [-119.575635, 35.639314, 28.653404, 2622.539789, 533.939438, 1419.687379, 497.01181, 3.875884, 5.440406, 0.212779, 3.096469],
  scaler_scale: [2.001767, 2.137898, 12.574438, 2138.352326, 410.79382, 1115.629252, 375.68478, 1.904873, 2.611617, 0.057109, 11.584474],
  ocean_categories: ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"],
};

const DEMO_FEATURE_IMPORTANCE = [
  { feature: "median_income", importance: 0.4851 },
  { feature: "ocean_proximity_INLAND", importance: 0.1445 },
  { feature: "population_per_household", importance: 0.1228 },
  { feature: "longitude", importance: 0.0577 },
  { feature: "latitude", importance: 0.0545 },
];

const INFLATION_MULTIPLIER = 3.9; // 1990 census dollars -> rough present-day estimate

const PRETTY_NAMES = {
  median_income: "Median income",
  "ocean_proximity_INLAND": "Inland (vs. coastal)",
  population_per_household: "People per household",
  longitude: "Longitude (E–W position)",
  latitude: "Latitude (N–S position)",
  housing_median_age: "Building age",
  rooms_per_household: "Rooms per household",
  bedrooms_per_room: "Bedroom ratio",
  total_rooms: "Total rooms",
  households: "Households",
  total_bedrooms: "Total bedrooms",
  population: "Population",
};

const form = document.getElementById("predict-form");
const submitBtn = document.getElementById("submit-btn");
const modeIndicator = document.getElementById("mode-indicator");

// ---- Live map signature -------------------------------------------------
// California's bounding box, mapped onto the SVG viewBox of the outline
// path drawn in index.html (viewBox 0 0 240 420).
const CA_BOUNDS = { lngMin: -124.4, lngMax: -114.1, latMin: 32.5, latMax: 42.0 };

function updateMapPin() {
  const lat = parseFloat(document.getElementById("latitude").value);
  const lng = parseFloat(document.getElementById("longitude").value);
  const pin = document.getElementById("pin");
  const cx_label = document.getElementById("coords-lat");
  const cy_label = document.getElementById("coords-lng");
  const crossX = document.getElementById("crosshair-x");
  const crossY = document.getElementById("crosshair-y");

  if (Number.isNaN(lat) || Number.isNaN(lng)) return;

  const xFrac = (lng - CA_BOUNDS.lngMin) / (CA_BOUNDS.lngMax - CA_BOUNDS.lngMin);
  const yFrac = (CA_BOUNDS.latMax - lat) / (CA_BOUNDS.latMax - CA_BOUNDS.latMin);
  const x = Math.min(Math.max(xFrac, 0), 1) * 240;
  const y = Math.min(Math.max(yFrac, 0), 1) * 420;

  pin.setAttribute("cx", x.toFixed(1));
  pin.setAttribute("cy", y.toFixed(1));
  crossX.setAttribute("y1", y.toFixed(1));
  crossX.setAttribute("y2", y.toFixed(1));
  crossY.setAttribute("x1", x.toFixed(1));
  crossY.setAttribute("x2", x.toFixed(1));

  cx_label.textContent = `LAT ${lat.toFixed(3)}`;
  cy_label.textContent = `LNG ${lng.toFixed(3)}`;
}

document.getElementById("latitude").addEventListener("input", updateMapPin);
document.getElementById("longitude").addEventListener("input", updateMapPin);

// ---- Slider live readouts ------------------------------------------------
const ageSlider = document.getElementById("housing_median_age");
const ageOut = document.getElementById("age-out");
ageSlider.addEventListener("input", () => { ageOut.textContent = `${ageSlider.value} yrs`; });

const incomeSlider = document.getElementById("median_income");
const incomeOut = document.getElementById("income-out");
function formatIncome() {
  const dollars = parseInt(incomeSlider.value, 10) * 1000;
  incomeOut.textContent = `$${dollars.toLocaleString()} / yr`;
}
incomeSlider.addEventListener("input", formatIncome);

// ---- Try to fetch live model stats (feature importance, metrics) --------
let liveFeatureImportance = null;
fetch("/api/stats")
  .then((r) => (r.ok ? r.json() : Promise.reject()))
  .then((data) => {
    liveFeatureImportance = data.feature_importance;
    document.getElementById("stat-r2").textContent = data.metrics.test_r2.toFixed(2);
    document.getElementById("stat-rmse").textContent =
      `$${Math.round(data.metrics.test_rmse).toLocaleString()}`;
  })
  .catch(() => {
    document.getElementById("stat-r2").textContent = "0.82";
    document.getElementById("stat-rmse").textContent = "$48,105";
  });

// ---- Demo-mode linear prediction -----------------------------------------
function predictDemo(payload) {
  const eng = {
    ...payload,
    rooms_per_household: payload.total_rooms / payload.households,
    bedrooms_per_room: payload.total_bedrooms / payload.total_rooms,
    population_per_household: payload.population / payload.households,
  };

  let z = DEMO_WEIGHTS.intercept;
  DEMO_WEIGHTS.numeric_features.forEach((name, i) => {
    const scaled = (eng[name] - DEMO_WEIGHTS.scaler_mean[i]) / DEMO_WEIGHTS.scaler_scale[i];
    z += scaled * DEMO_WEIGHTS.coefficients[i];
  });
  DEMO_WEIGHTS.ocean_categories.forEach((cat) => {
    const idx = DEMO_WEIGHTS.feature_order.indexOf(`ocean_proximity_${cat}`);
    if (idx >= 0 && payload.ocean_proximity === cat) {
      z += DEMO_WEIGHTS.coefficients[idx];
    }
  });

  const point = Math.max(z, 15000);
  // Demo mode has no per-tree disagreement to measure, so we use a flat
  // +/-12% band — clearly an approximation, unlike the live model's
  // real ensemble-disagreement range.
  return {
    prediction_1990_dollars: point,
    prediction_today_estimate: point * INFLATION_MULTIPLIER,
    range_today_estimate: {
      low: point * 0.88 * INFLATION_MULTIPLIER,
      high: point * 1.12 * INFLATION_MULTIPLIER,
    },
    nearby_district_count: null,
    nearby_avg_1990_dollars: null,
    _demo: true,
  };
}

// ---- Rendering -------------------------------------------------------
function money(n) {
  return `$${Math.round(n).toLocaleString()}`;
}

function renderImportance(list) {
  const container = document.getElementById("importance-bars");
  container.innerHTML = "";
  const top5 = list.slice(0, 5);
  const max = Math.max(...top5.map((f) => f.importance));
  top5.forEach((f) => {
    const row = document.createElement("div");
    row.className = "imp-row";
    const pct = Math.round((f.importance / max) * 100);
    row.innerHTML = `
      <span class="imp-name">${PRETTY_NAMES[f.feature] || f.feature}</span>
      <span class="imp-track"><span class="imp-fill" style="width:${pct}%"></span></span>
      <span class="imp-pct">${(f.importance * 100).toFixed(1)}%</span>
    `;
    container.appendChild(row);
  });
}

function renderResult(result) {
  document.getElementById("result-empty").classList.add("hidden");
  document.getElementById("result-error").classList.add("hidden");
  document.getElementById("result-content").classList.remove("hidden");

  document.getElementById("price-main").textContent = money(result.prediction_today_estimate);
  document.getElementById("price-range").textContent =
    `Likely range: ${money(result.range_today_estimate.low)} – ${money(result.range_today_estimate.high)}`;
  document.getElementById("price-1990").textContent = money(result.prediction_1990_dollars);
  document.getElementById("nearby-avg").textContent = result.nearby_avg_1990_dollars
    ? `${money(result.nearby_avg_1990_dollars)} (${result.nearby_district_count} districts)`
    : "Unavailable in demo mode";

  renderImportance(liveFeatureImportance || DEMO_FEATURE_IMPORTANCE);
}

function renderError(message) {
  document.getElementById("result-empty").classList.add("hidden");
  document.getElementById("result-content").classList.add("hidden");
  const errEl = document.getElementById("result-error");
  errEl.classList.remove("hidden");
  errEl.textContent = message;
}

// ---- Form submit -------------------------------------------------------
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  submitBtn.disabled = true;
  submitBtn.querySelector("span").textContent = "Appraising…";

  const payload = {
    latitude: parseFloat(document.getElementById("latitude").value),
    longitude: parseFloat(document.getElementById("longitude").value),
    housing_median_age: parseFloat(document.getElementById("housing_median_age").value),
    median_income: parseFloat(document.getElementById("median_income").value) / 10, // slider is in $1000s; dataset units are $10,000s
    households: parseFloat(document.getElementById("households").value),
    population: parseFloat(document.getElementById("population").value),
    total_rooms: parseFloat(document.getElementById("total_rooms").value),
    total_bedrooms: parseFloat(document.getElementById("total_bedrooms").value),
    ocean_proximity: document.getElementById("ocean_proximity").value,
  };

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.error || `Server responded ${res.status}`);
    }
    const result = await res.json();
    modeIndicator.textContent = "Live prediction from the pretrained RandomForest model";
    modeIndicator.className = "mode-indicator live";
    renderResult(result);
  } catch (err) {
    // Network-level failure (no backend running) -> demo fallback.
    // A validation error from a *reachable* backend should NOT silently
    // fall back — it should tell the user what's wrong with their input.
    if (err instanceof TypeError) {
      const demoResult = predictDemo(payload);
      modeIndicator.textContent = "Demo estimate (no backend detected) — run app.py for the real model";
      modeIndicator.className = "mode-indicator demo";
      renderResult(demoResult);
    } else {
      renderError(err.message);
    }
  } finally {
    submitBtn.disabled = false;
    submitBtn.querySelector("span").textContent = "Appraise district";
  }
});

// ---- Init ---------------------------------------------------------------
updateMapPin();
formatIncome();
