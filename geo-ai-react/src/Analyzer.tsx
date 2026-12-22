import { useEffect, useMemo, useState } from "react";
import type { PredictionResult } from "./types";

type ViewKey = "combined" | "original" | "detection" | "segmentation" | "heatmap";

const VIEWS: { key: ViewKey; label: string }[] = [
  { key: "combined", label: "Combined" },
  { key: "original", label: "Original" },
  { key: "detection", label: "Detection" },
  { key: "segmentation", label: "Segmentation" },
  { key: "heatmap", label: "Heatmap" },
];

const CLASSES = ["vegetation", "ruins", "structures", "boulders", "others"] as const;

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

async function errorMessage(res: Response): Promise<string> {
  try {
    const body = await res.json();
    const d = body.detail ?? body;
    if (typeof d === "string") return d;
    return d.error ?? JSON.stringify(d);
  } catch {
    return `Request failed (${res.status})`;
  }
}

export default function Analyzer() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [lat, setLat] = useState("15.3350");
  const [lon, setLon] = useState("76.4600");
  const [confidence, setConfidence] = useState(0.25);
  const [show, setShow] = useState<Record<string, boolean>>(
    Object.fromEntries(CLASSES.map((c) => [c, true]))
  );
  const [aiInsight, setAiInsight] = useState(false);
  const [apiKey, setApiKey] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [view, setView] = useState<ViewKey>("combined");
  const [online, setOnline] = useState<boolean | null>(null);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => setOnline(r.ok))
      .catch(() => setOnline(false));
  }, []);

  useEffect(() => {
    if (!file) return setPreview("");
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const latNum = Number(lat);
  const lonNum = Number(lon);
  const coordsValid =
    lat.trim() !== "" && lon.trim() !== "" &&
    Number.isFinite(latNum) && Number.isFinite(lonNum) &&
    Math.abs(latNum) <= 90 && Math.abs(lonNum) <= 180;

  async function analyze() {
    if (!file || !coordsValid) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const fd = new FormData();
      fd.append("image", file);
      fd.append("lat", lat);
      fd.append("lon", lon);
      fd.append("confidence", String(confidence));
      CLASSES.forEach((c) => fd.append(`show_${c}`, String(show[c])));
      fd.append("use_ai_insight", String(aiInsight));
      if (aiInsight && apiKey.trim()) fd.append("api_key", apiKey.trim());
      const res = await fetch("/api/predict", { method: "POST", body: fd });
      if (!res.ok) throw new Error(await errorMessage(res));
      setResult((await res.json()) as PredictionResult);
      setView("combined");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unexpected error");
    } finally {
      setLoading(false);
    }
  }

  const composition = useMemo(() => {
    if (!result) return [];
    const m = result.metrics;
    return [
      { label: "Vegetation", value: m.vegetation, color: "#3f8f5b" },
      { label: "Ruins", value: m.ruins, color: "#c0563c" },
      { label: "Structures", value: m.structures, color: "#4a6fa5" },
      { label: "Boulders", value: m.boulders, color: "#8a7f72" },
    ];
  }, [result]);

  const shapRows = useMemo(() => {
    if (!result) return [];
    return result.shap
      .map((s) => ({
        name: String(s.feature ?? s.name ?? "feature"),
        val: Number(s.impact ?? s.value ?? 0),
      }))
      .filter((s) => Number.isFinite(s.val));
  }, [result]);
  const shapMax = Math.max(0.0001, ...shapRows.map((s) => Math.abs(s.val)));

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="logo">▲</div>
          <div>
            <h1>Archaeological Site Mapping</h1>
            <p>AI-driven detection, segmentation &amp; erosion risk</p>
          </div>
        </div>
        <nav className="nav">
          <a href="#/">Home</a>
          <a href="#/analyze" className="active">Analysis</a>
        </nav>
        <span className={`status ${online === null ? "" : online ? "ok" : "bad"}`}>
          <i /> {online === null ? "Checking API" : online ? "API online" : "API offline"}
        </span>
      </header>

      <main className="layout">
        <aside className="panel controls">
          <h2>Analysis setup</h2>

          <label className={`drop ${file ? "has" : ""}`}>
            <input
              type="file"
              accept="image/*"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            />
            {preview ? (
              <img src={preview} alt="Selected" />
            ) : (
              <span>
                <b>Upload aerial / satellite image</b>
                <small>JPG or PNG</small>
              </span>
            )}
          </label>
          {file && <p className="filename">{file.name}</p>}

          <div className="row">
            <div className="field">
              <label htmlFor="lat">Latitude</label>
              <input id="lat" value={lat} onChange={(e) => setLat(e.target.value)} />
            </div>
            <div className="field">
              <label htmlFor="lon">Longitude</label>
              <input id="lon" value={lon} onChange={(e) => setLon(e.target.value)} />
            </div>
          </div>
          {!coordsValid && <p className="hint err">Enter valid coordinates (lat ±90, lon ±180).</p>}

          <div className="field">
            <label htmlFor="conf">
              Detection confidence <b>{confidence.toFixed(2)}</b>
            </label>
            <input
              id="conf"
              type="range"
              min={0.05}
              max={0.95}
              step={0.05}
              value={confidence}
              onChange={(e) => setConfidence(Number(e.target.value))}
            />
          </div>

          <div className="field">
            <label>Visible classes</label>
            <div className="chips">
              {CLASSES.map((c) => (
                <button
                  key={c}
                  type="button"
                  className={`chip ${show[c] ? "on" : ""}`}
                  onClick={() => setShow({ ...show, [c]: !show[c] })}
                >
                  {c}
                </button>
              ))}
            </div>
          </div>

          <label className="toggle">
            <input type="checkbox" checked={aiInsight} onChange={(e) => setAiInsight(e.target.checked)} />
            <span>Generate AI insight (Groq)</span>
          </label>
          {aiInsight && (
            <div className="field">
              <input
                type="password"
                placeholder="Groq API key (optional if set on server)"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
              />
            </div>
          )}

          <button className="primary" disabled={!file || !coordsValid || loading} onClick={analyze}>
            {loading ? (<><span className="spinner" /> Analyzing…</>) : "Run analysis"}
          </button>
          {error && <div className="alert">{error}</div>}
        </aside>

        <section className="results">
          {!result && !loading && (
            <div className="panel empty">
              <h2>No analysis yet</h2>
              <p>Upload an image, set its coordinates and run the analysis to see detections, land-cover segmentation and erosion risk.</p>
            </div>
          )}
          {loading && (
            <div className="panel empty">
              <span className="spinner big" />
              <p>Running detection, segmentation and terrain model…</p>
            </div>
          )}

          {result && (
            <>
              <div className="panel viewer">
                <div className="tabs">
                  {VIEWS.map((v) => (
                    <button key={v.key} className={view === v.key ? "active" : ""} onClick={() => setView(v.key)}>
                      {v.label}
                    </button>
                  ))}
                </div>
                <img src={result.images[view]} alt={view} />
              </div>

              <div className="grid2">
                <div className="panel risk">
                  <h3>Erosion risk</h3>
                  <div className={`gauge ${result.riskLabel.toLowerCase()}`}>
                    <strong>{pct(result.probability)}</strong>
                    <span>{result.riskLabel}</span>
                  </div>
                  <div className="bar"><div style={{ width: pct(result.probability) }} className={result.riskLabel.toLowerCase()} /></div>
                </div>

                <div className="panel">
                  <h3>Land composition</h3>
                  {composition.map((c) => (
                    <div className="meter" key={c.label}>
                      <span>{c.label}</span>
                      <div className="bar"><div style={{ width: pct(Math.min(1, c.value)), background: c.color }} /></div>
                      <b>{pct(c.value)}</b>
                    </div>
                  ))}
                </div>
              </div>

              <div className="panel">
                <h3>Terrain metrics</h3>
                <dl className="stats">
                  <div><dt>Elevation</dt><dd>{result.metrics.elevation.toFixed(0)} m</dd></div>
                  <div><dt>Slope</dt><dd>{result.metrics.slope.toFixed(1)}°</dd></div>
                  <div><dt>Rainfall</dt><dd>{result.metrics.rainfall.toFixed(0)} mm / 30 d</dd></div>
                  <div><dt>Soil</dt><dd className="cap">{result.metrics.soil}</dd></div>
                </dl>
              </div>

              <div className="panel">
                <h3>
                  Insight <small className="tag">{result.insightMode}</small>
                </h3>
                <p className="insight">{result.explanation}</p>
                {result.insightStatus && <p className="hint err">{result.insightStatus}</p>}
              </div>

              {shapRows.length > 0 && (
                <div className="panel">
                  <h3>Top risk drivers</h3>
                  {shapRows.map((s) => (
                    <div className="meter" key={s.name}>
                      <span>{s.name}</span>
                      <div className="bar"><div style={{ width: `${(Math.abs(s.val) / shapMax) * 100}%`, background: s.val >= 0 ? "#c0563c" : "#3f8f5b" }} /></div>
                      <b>{s.val.toFixed(3)}</b>
                    </div>
                  ))}
                </div>
              )}
            </>
          )}
        </section>
      </main>
    </div>
  );
}
