"use strict";

(() => {
  // Laisser vide si le front est servi par Flask (même origine).
  const API_BASE = "";

  // Description des champs (l'ordre = l'ordre d'affichage)
  const FIELDS = [
    { name: "MedInc",     label: "Revenu médian",        unit: "× 10 000 $",  step: 0.1,  decimals: 2, hint: "Ex. 5.2 = 52 000 $ par an" },
    { name: "HouseAge",   label: "Âge médian du bâti",   unit: "années",      step: 1,    decimals: 0, hint: "Ancienneté des logements" },
    { name: "AveRooms",   label: "Pièces par logement",  unit: "moyenne",     step: 0.1,  decimals: 2, hint: "Nombre moyen de pièces" },
    { name: "AveBedrms",  label: "Chambres par logement", unit: "moyenne",    step: 0.05, decimals: 2, hint: "Doit être ≤ pièces" },
    { name: "Population", label: "Population",           unit: "habitants",   step: 1,    decimals: 0, hint: "Habitants du quartier" },
    { name: "AveOccup",   label: "Occupants par logement", unit: "moyenne",   step: 0.1,  decimals: 2, hint: "Taille moyenne des ménages" },
    { name: "Latitude",   label: "Latitude",             unit: "°N",          step: 0.01, decimals: 2, hint: "Ex. 34.05 (Los Angeles)" },
    { name: "Longitude",  label: "Longitude",            unit: "°E",          step: 0.01, decimals: 2, hint: "Ex. -118.25 (Los Angeles)" },
  ];

  const PRESETS = {
    la:       { MedInc: 3.5, HouseAge: 30, AveRooms: 5.0, AveBedrms: 1.10, Population: 2000, AveOccup: 3.2, Latitude: 34.05, Longitude: -118.25 },
    sf:       { MedInc: 5.5, HouseAge: 40, AveRooms: 5.0, AveBedrms: 1.05, Population: 1500, AveOccup: 2.5, Latitude: 37.77, Longitude: -122.42 },
    fresno:   { MedInc: 2.5, HouseAge: 25, AveRooms: 5.2, AveBedrms: 1.10, Population: 1400, AveOccup: 3.3, Latitude: 36.74, Longitude: -119.78 },
    paloalto: { MedInc: 9.0, HouseAge: 30, AveRooms: 6.5, AveBedrms: 1.00, Population: 1200, AveOccup: 2.6, Latitude: 37.44, Longitude: -122.14 },
  };

  const GAUGE_MAX = 500000;
  const usd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });

  const $ = (id) => document.getElementById(id);
  const form = $("predict-form");
  const fieldsBox = $("fields");
  const submitBtn = $("submit-btn");
  const spinner = submitBtn.querySelector(".spinner");
  const btnLabel = submitBtn.querySelector(".btn-label");

  let META = null;

  // ---------- Utilitaires DOM (pas d'innerHTML : pas d'injection possible) ----------
  function el(tag, props = {}, text = "") {
    const node = document.createElement(tag);
    Object.entries(props).forEach(([k, v]) => {
      if (k === "className") node.className = v;
      else node.setAttribute(k, v);
    });
    if (text) node.textContent = text;
    return node;
  }

  function round(value, decimals) {
    const p = 10 ** decimals;
    return Math.round(value * p) / p;
  }

  // ---------- Construction du formulaire ----------
  function buildForm() {
    fieldsBox.replaceChildren();
    FIELDS.forEach((f) => {
      const b = META.bounds[f.name];
      const median = META.ranges[f.name].median;

      const wrap = el("div", { className: "field" });
      const label = el("label", { for: f.name }, f.label + " ");
      label.appendChild(el("span", { className: "unit" }, `(${f.unit})`));

      const input = el("input", {
        id: f.name, name: f.name, type: "number", inputmode: "decimal",
        step: "any", min: String(b.min), max: String(b.max),
        value: String(round(median, f.decimals)), required: "required",
        "aria-describedby": `${f.name}-err`,
      });
      const hint = el("span", { className: "hint" },
        `${f.hint} · plage : ${round(b.min, 2)} à ${round(b.max, 2)}`);
      const err = el("span", { className: "field-error", id: `${f.name}-err` });

      input.addEventListener("input", () => setFieldError(f.name, ""));
      wrap.append(label, input, hint, err);
      fieldsBox.appendChild(wrap);
    });
  }

  function setFieldError(name, message) {
    const input = $(name);
    $(`${name}-err`).textContent = message;
    if (message) input.setAttribute("aria-invalid", "true");
    else input.removeAttribute("aria-invalid");
  }

  function applyValues(values) {
    FIELDS.forEach((f) => {
      $(f.name).value = String(values[f.name]);
      setFieldError(f.name, "");
    });
    hideError();
  }

  // ---------- Validation côté client (le serveur revalide de toute façon) ----------
  function validate() {
    const values = {};
    const errors = {};

    FIELDS.forEach((f) => {
      const raw = $(f.name).value.trim();
      if (raw === "") { errors[f.name] = "Champ requis."; return; }
      const val = Number(raw);
      if (!Number.isFinite(val)) { errors[f.name] = "Valeur numérique attendue."; return; }
      const b = META.bounds[f.name];
      if (val < b.min || val > b.max) {
        errors[f.name] = `Doit être compris entre ${round(b.min, 2)} et ${round(b.max, 2)}.`;
        return;
      }
      values[f.name] = val;
    });

    if (!errors.AveRooms && !errors.AveBedrms && values.AveBedrms > values.AveRooms) {
      errors.AveBedrms = "Ne peut pas dépasser le nombre de pièces.";
    }

    FIELDS.forEach((f) => setFieldError(f.name, errors[f.name] || ""));
    return { values, errors };
  }

  // ---------- Affichage ----------
  function segment(price) {
    if (price < 150000) return { cls: "low",  label: "Segment abordable" };
    if (price < 300000) return { cls: "mid",  label: "Segment intermédiaire" };
    if (price < 450000) return { cls: "high", label: "Segment élevé" };
    return { cls: "top", label: "Segment très élevé" };
  }

  function showResult(data) {
    const price = data.prediction_usd;
    const rmse = META.metrics.RMSE * META.target_scale;
    const seg = segment(price);

    $("price").textContent = usd.format(price);
    $("range").textContent =
      `Fourchette indicative (± 1 RMSE) : ${usd.format(Math.max(0, price - rmse))} à ${usd.format(price + rmse)}`;
    $("badge").textContent = seg.label;
    $("badge").className = `badge ${seg.cls}`;
    $("result-model").textContent = data.model;

    const fill = $("gauge-fill");
    fill.className = `gauge-fill ${seg.cls}`;
    fill.style.width = "0";
    requestAnimationFrame(() => {
      fill.style.width = `${Math.min(price / GAUGE_MAX, 1) * 100}%`;
    });

    $("placeholder").hidden = true;
    hideError();
    $("result").hidden = false;
  }

  function showError(message) {
    $("result").hidden = true;
    $("placeholder").hidden = true;
    const box = $("error");
    box.textContent = message;
    box.hidden = false;
  }

  function hideError() {
    $("error").hidden = true;
  }

  function setLoading(loading) {
    submitBtn.disabled = loading;
    spinner.hidden = !loading;
    btnLabel.textContent = loading ? "Calcul en cours..." : "Estimer la valeur";
  }

  // ---------- Appels API ----------
  async function loadMetadata() {
    try {
      const resp = await fetch(`${API_BASE}/metadata`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      META = await resp.json();
      buildForm();
      $("m-r2").textContent = META.metrics.R2.toFixed(3);
      $("m-mae").textContent = usd.format(META.metrics.MAE * META.target_scale);
      $("m-rmse").textContent = usd.format(META.metrics.RMSE * META.target_scale);
      $("m-train").textContent = META.n_train.toLocaleString("fr-FR");
    } catch (e) {
      showError("Impossible de joindre l'API. Vérifiez que le serveur Flask est lancé (python app.py).");
      submitBtn.disabled = true;
    }
  }

  async function onSubmit(event) {
    event.preventDefault();
    if (!META) return;

    const { values, errors } = validate();
    const firstInvalid = FIELDS.find((f) => errors[f.name]);
    if (firstInvalid) { $(firstInvalid.name).focus(); return; }

    setLoading(true);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 10000);

    try {
      const resp = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(values),
        signal: controller.signal,
      });

      let data = null;
      try { data = await resp.json(); } catch (_) { /* réponse non JSON */ }

      if (!resp.ok || !data || data.status !== "success") {
        showError((data && data.message) || `Erreur serveur (HTTP ${resp.status}).`);
        return;
      }
      showResult(data);
    } catch (e) {
      showError(e.name === "AbortError"
        ? "Délai dépassé : le serveur n'a pas répondu à temps."
        : "Impossible de joindre l'API. Vérifiez votre connexion et le serveur Flask.");
    } finally {
      clearTimeout(timer);
      setLoading(false);
    }
  }

  // ---------- Initialisation ----------
  form.addEventListener("submit", onSubmit);

  $("reset-btn").addEventListener("click", () => {
    if (!META) return;
    buildForm();
    $("result").hidden = true;
    hideError();
    $("placeholder").hidden = false;
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!META) return;
      applyValues(PRESETS[btn.dataset.preset]);
    });
  });

  loadMetadata();
})();
