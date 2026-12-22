import { useEffect, useState } from "react";
import HeroCanvas from "./HeroCanvas";

const FEATURES = [
  { title: "Object detection", text: "YOLOv8 locates ruins, structures, boulders, vegetation and other features in aerial or satellite imagery, with a confidence score for every box." },
  { title: "Land-cover segmentation", text: "A DeepLabV3+ (ResNet34) network labels every pixel, giving the exact share of vegetation, ruins, structures and boulders in the scene." },
  { title: "Erosion risk prediction", text: "An XGBoost model combines the image findings with slope, elevation, rainfall and soil type to estimate how likely the site is to erode." },
  { title: "Explainable results", text: "SHAP shows which factors drive the risk, and an optional Groq-powered summary explains the result in plain language." },
];

const STEPS = [
  { n: "1", title: "Upload", text: "Add an aerial or satellite image and enter its latitude and longitude." },
  { n: "2", title: "Analyze", text: "The backend runs detection and segmentation, then fetches live terrain data for the location." },
  { n: "3", title: "Review", text: "Inspect overlays, land composition, terrain metrics, risk level and the main risk drivers." },
];

const STACK = ["YOLOv8", "DeepLabV3+", "XGBoost", "SHAP", "PyTorch", "FastAPI", "React", "TypeScript", "Vite"];

const WORDS = ["ruins", "structures", "boulders", "vegetation", "erosion risk"];

const STATS = [
  { v: "5", l: "land-cover classes" },
  { v: "3", l: "AI models" },
  { v: "Live", l: "terrain & weather data" },
];

function useCycle(n: number, ms: number) {
  const [i, setI] = useState(0);
  useEffect(() => {
    const id = setInterval(() => setI((x) => (x + 1) % n), ms);
    return () => clearInterval(id);
  }, [n, ms]);
  return i;
}

function useReveal() {
  useEffect(() => {
    const els = document.querySelectorAll(".reveal");
    const io = new IntersectionObserver(
      (entries) => entries.forEach((e) => e.isIntersecting && e.target.classList.add("in")),
      { threshold: 0.15 }
    );
    els.forEach((el) => io.observe(el));
    return () => io.disconnect();
  }, []);
}

export default function Home() {
  const wi = useCycle(WORDS.length, 2200);
  useReveal();
  return (
    <div className="home">
      <header className="topbar">
        <div className="brand">
          <div className="logo">▲</div>
          <div>
            <h1>Archaeological Site Mapping</h1>
            <p>AI-driven detection, segmentation &amp; erosion risk</p>
          </div>
        </div>
        <nav className="nav">
          <a href="#/" className="active">Home</a>
          <a href="#/analyze">Analysis</a>
        </nav>
      </header>

      <section className="hero">
        <HeroCanvas />
        <div className="hero-inner">
          <span className="eyebrow"><i className="pulse" /> Infosys Springboard Internship Project</span>
          <h2>
            See what the land
            <br />
            is hiding. Spot <span className="word" key={wi}>{WORDS[wi]}</span>
            <br />
            from a single image.
          </h2>
          <p>
            An end-to-end AI system that reads aerial and satellite imagery of archaeological sites, identifies what is
            on the ground, and predicts erosion risk using live terrain and weather data.
          </p>
          <div className="hero-actions">
            <a className="cta glow" href="#/analyze">Launch analysis <span>→</span></a>
            <a className="ghost" href="#how">How it works</a>
          </div>
          <div className="stats-row">
            {STATS.map((s) => (
              <div key={s.l}><strong>{s.v}</strong><span>{s.l}</span></div>
            ))}
          </div>
        </div>
      </section>

      <section className="section">
        <h3 className="sec-title">What it does</h3>
        <div className="cards">
          {FEATURES.map((f) => (
            <div className="card reveal" key={f.title}>
              <h4>{f.title}</h4>
              <p>{f.text}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="section" id="how">
        <h3 className="sec-title">How it works</h3>
        <div className="steps">
          {STEPS.map((s) => (
            <div className="step reveal" key={s.n}>
              <span className="num">{s.n}</span>
              <div>
                <h4>{s.title}</h4>
                <p>{s.text}</p>
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="section">
        <h3 className="sec-title">Built with</h3>
        <div className="chips static">
          {STACK.map((t) => (
            <span className="chip on" key={t}>{t}</span>
          ))}
        </div>
      </section>

      <section className="section">
        <div className="dev reveal">
          <div className="avatar">MP</div>
          <div>
            <span className="eyebrow dark">Developed by</span>
            <h3>Maturi Pardha Saradhi</h3>
            <p>AIML Intern, Infosys Springboard</p>
          </div>
          <a className="cta" href="#/analyze">Try it now</a>
        </div>
      </section>

      <footer className="footer">© {new Date().getFullYear()} Maturi Pardha Saradhi · Archaeological Site Mapping AI</footer>
    </div>
  );
}
