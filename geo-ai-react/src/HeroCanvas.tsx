import { useEffect, useRef } from "react";

interface Target { x: number; y: number; w: number; h: number; label: string; color: string; conf: number }

const TARGETS: Target[] = [
  { x: 0.05, y: 0.2, w: 0.14, h: 0.2, label: "ruins", color: "#ff6b4a", conf: 0.92 },
  { x: 0.2, y: 0.62, w: 0.12, h: 0.16, label: "boulders", color: "#4de3e3", conf: 0.81 },
  { x: 0.76, y: 0.18, w: 0.17, h: 0.22, label: "structures", color: "#5b8dff", conf: 0.87 },
  { x: 0.7, y: 0.6, w: 0.2, h: 0.2, label: "vegetation", color: "#5be38a", conf: 0.95 },
  { x: 0.42, y: 0.8, w: 0.1, h: 0.12, label: "ruins", color: "#ff6b4a", conf: 0.78 },
];

export default function HeroCanvas() {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current!;
    const ctx = canvas.getContext("2d")!;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let w = 0, h = 0, raf = 0, mx = 0, my = 0;

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = canvas.clientWidth;
      h = canvas.clientHeight;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    window.addEventListener("resize", resize);
    const onMove = (e: MouseEvent) => {
      mx = e.clientX / window.innerWidth - 0.5;
      my = e.clientY / window.innerHeight - 0.5;
    };
    window.addEventListener("mousemove", onMove);

    const draw = (ms: number) => {
      const t = ms / 1000;
      ctx.clearRect(0, 0, w, h);

      // topographic contour lines
      const lines = 26;
      for (let k = 0; k < lines; k++) {
        const base = (h * (k + 1)) / (lines + 1);
        ctx.beginPath();
        for (let x = 0; x <= w; x += 8) {
          const y =
            base +
            Math.sin(x * 0.004 + t * 0.35 + k * 0.45 + mx * 2) * 26 +
            Math.sin(x * 0.011 - t * 0.22 + k * 0.8) * 11 +
            my * 14;
          x === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        }
        ctx.strokeStyle = `rgba(110,210,150,${k % 5 === 0 ? 0.28 : 0.11})`;
        ctx.lineWidth = k % 5 === 0 ? 1.4 : 1;
        ctx.stroke();
      }

      // scan beam
      const period = 9;
      const prog = reduce ? 0.6 : (t % period) / period;
      const sx = -80 + prog * (w + 160);
      const g = ctx.createLinearGradient(sx - 120, 0, sx, 0);
      g.addColorStop(0, "rgba(91,227,138,0)");
      g.addColorStop(1, "rgba(91,227,138,0.22)");
      ctx.fillStyle = g;
      ctx.fillRect(sx - 120, 0, 120, h);
      ctx.fillStyle = "rgba(160,255,190,0.9)";
      ctx.fillRect(sx, 0, 1.5, h);

      // detection targets lock on when the beam passes
      ctx.font = "600 12px Inter, sans-serif";
      for (const tg of TARGETS) {
        const bx = tg.x * w, by = tg.y * h, bw = tg.w * w, bh = tg.h * h;
        if (sx < bx) continue;
        const age = Math.min(1, (sx - bx) / 160);
        const fade = prog > 0.92 ? Math.max(0, (1 - prog) / 0.08) : 1;
        const a = age * fade;
        if (a <= 0.01) continue;
        const cx = bx + (1 - age) * 10, cy = by + (1 - age) * 10;
        const cw = bw - (1 - age) * 20, ch = bh - (1 - age) * 20;
        ctx.globalAlpha = a;
        ctx.fillStyle = tg.color + "22";
        ctx.fillRect(cx, cy, cw, ch);
        ctx.strokeStyle = tg.color;
        ctx.lineWidth = 2;
        const c = 12;
        ctx.beginPath();
        ctx.moveTo(cx, cy + c); ctx.lineTo(cx, cy); ctx.lineTo(cx + c, cy);
        ctx.moveTo(cx + cw - c, cy); ctx.lineTo(cx + cw, cy); ctx.lineTo(cx + cw, cy + c);
        ctx.moveTo(cx + cw, cy + ch - c); ctx.lineTo(cx + cw, cy + ch); ctx.lineTo(cx + cw - c, cy + ch);
        ctx.moveTo(cx + c, cy + ch); ctx.lineTo(cx, cy + ch); ctx.lineTo(cx, cy + ch - c);
        ctx.stroke();
        const label = `${tg.label} ${tg.conf.toFixed(2)}`;
        const tw = ctx.measureText(label).width + 12;
        ctx.fillStyle = tg.color;
        ctx.fillRect(cx, cy - 20, tw, 20);
        ctx.fillStyle = "#08130e";
        ctx.fillText(label, cx + 6, cy - 6);
        ctx.globalAlpha = 1;
      }

      if (!reduce) raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", resize);
      window.removeEventListener("mousemove", onMove);
    };
  }, []);

  return <canvas ref={ref} className="hero-canvas" aria-hidden="true" />;
}
