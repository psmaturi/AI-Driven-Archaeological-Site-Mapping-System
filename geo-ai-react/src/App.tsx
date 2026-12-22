import { useEffect, useState } from "react";
import Home from "./Home";
import Analyzer from "./Analyzer";

const routeFromHash = () => (window.location.hash.startsWith("#/analyze") ? "analyze" : "home");

export default function App() {
  const [route, setRoute] = useState(routeFromHash());

  useEffect(() => {
    const onChange = () => {
      setRoute(routeFromHash());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);

  return route === "analyze" ? <Analyzer /> : <Home />;
}
