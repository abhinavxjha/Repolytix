import { useEffect, useRef } from "react";

interface Props {
  theme: "dark" | "light";
  subtle?: boolean;
}

const CODE_TOKENS = [
  "import",
  "graph",
  "ast",
  "export",
  "fn()",
  "class",
  "src/",
  "deps",
  "→",
  "{}",
  "</>",
  "ref",
];

/**
 * Low-contrast ambient backdrop inspired by repository graphs, luminous
 * curved arcs, drifting nodes, and code-token particles.
 * Adapts cleanly to both dark and light themes and respects reduced motion.
 */
export function AmbientBackground({ theme, subtle = false }: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const prefersReduced =
      window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let animId = 0;
    let width = 0;
    let height = 0;

    interface NodeDot {
      x: number;
      y: number;
      vx: number;
      vy: number;
      r: number;
      hue: number;
      phase: number;
    }

    interface FloatingToken {
      x: number;
      y: number;
      vx: number;
      vy: number;
      text: string;
      alpha: number;
    }

    let nodes: NodeDot[] = [];
    let tokens: FloatingToken[] = [];

    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;
      canvas!.width = Math.floor(width * dpr);
      canvas!.height = Math.floor(height * dpr);
      canvas!.style.width = `${width}px`;
      canvas!.style.height = `${height}px`;
      ctx!.setTransform(dpr, 0, 0, dpr, 0, 0);

      const nodeCount = subtle ? 22 : Math.min(40, Math.max(20, Math.floor(width / 38)));
      nodes = Array.from({ length: nodeCount }, (_, i) => ({
        x: Math.random() * width,
        y: Math.random() * height,
        vx: (Math.random() - 0.5) * 0.38,
        vy: (Math.random() - 0.5) * 0.32,
        r: Math.random() * 1.6 + 0.9,
        hue: i % 3 === 0 ? 218 : i % 3 === 1 ? 242 : 265,
        phase: Math.random() * Math.PI * 2,
      }));

      const tokenCount = subtle ? 0 : 4;
      tokens = Array.from({ length: tokenCount }, (_, i) => ({
        x: Math.random() * width,
        y: Math.random() * height,
        vx: (Math.random() - 0.5) * 0.08,
        vy: -0.05 - Math.random() * 0.07,
        text: CODE_TOKENS[i % CODE_TOKENS.length],
        alpha: 0.025 + Math.random() * 0.025,
      }));
    }

    function draw(time: number) {
      ctx!.clearRect(0, 0, width, height);
      const isLight = theme === "light";
      const linkDist = subtle ? 130 : 155;
      const scale = subtle ? 0.55 : 1;

      for (const n of nodes) {
        if (!prefersReduced) {
          n.x += n.vx;
          n.y += n.vy;
          if (n.x < -20) n.x = width + 20;
          if (n.x > width + 20) n.x = -20;
          if (n.y < -20) n.y = height + 20;
          if (n.y > height + 20) n.y = -20;
        }
      }

      // Faint dependency links between nearby nodes.
      ctx!.lineWidth = 0.85;
      for (let i = 0; i < nodes.length; i++) {
        for (let j = i + 1; j < nodes.length; j++) {
          const dx = nodes[i].x - nodes[j].x;
          const dy = nodes[i].y - nodes[j].y;
          const dist = Math.hypot(dx, dy);
          if (dist < linkDist) {
            const strength = (1 - dist / linkDist) * scale;
            ctx!.strokeStyle = isLight
              ? `rgba(79, 70, 229, ${strength * 0.14})`
              : `rgba(148, 163, 255, ${strength * 0.16})`;
            ctx!.beginPath();
            ctx!.moveTo(nodes[i].x, nodes[i].y);
            ctx!.lineTo(nodes[j].x, nodes[j].y);
            ctx!.stroke();
          }
        }
      }

      // Soft glowing nodes.
      for (const n of nodes) {
        const pulse = prefersReduced
          ? 1
          : 0.72 + 0.28 * Math.sin(time * 0.0014 + n.phase);
        const a = (isLight ? 0.28 : 0.44) * pulse * scale;
        ctx!.beginPath();
        ctx!.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx!.fillStyle = isLight
          ? `hsla(${n.hue}, 70%, 54%, ${a})`
          : `hsla(${n.hue}, 88%, 78%, ${a})`;
        ctx!.fill();
      }

      // Ultra-subtle floating code tokens.
      ctx!.font = '500 11px "JetBrains Mono", ui-monospace, monospace';
      for (const t of tokens) {
        if (!prefersReduced) {
          t.x += t.vx;
          t.y += t.vy;
          if (t.y < -20) {
            t.y = height + 20;
            t.x = Math.random() * width;
          }
        }
        const a = t.alpha * scale * (isLight ? 1.25 : 1);
        ctx!.fillStyle = isLight
          ? `rgba(67, 56, 202, ${a})`
          : `rgba(199, 210, 254, ${a})`;
        ctx!.fillText(t.text, t.x, t.y);
      }

      if (!prefersReduced) {
        animId = window.requestAnimationFrame(draw);
      }
    }

    resize();
    draw(0);
    const onResize = () => { resize(); if (prefersReduced) draw(0); };
    window.addEventListener("resize", onResize);

    return () => {
      window.removeEventListener("resize", onResize);
      if (animId) window.cancelAnimationFrame(animId);
    };
  }, [theme, subtle]);

  return (
    <div className={`ambient-bg ${subtle ? "subtle" : ""}`} aria-hidden="true">
      {/* Blurred sweeping luminous arcs behind the hero glass card */}
      <div className="arc-glow arc-indigo" />
      <div className="arc-glow arc-blue" />
      <div className="arc-glow arc-violet" />
      <svg
        className="hero-arcs"
        viewBox="0 0 1440 900"
        preserveAspectRatio="xMidYMid slice"
      >
        <defs>
          <linearGradient id="repolytixArc1" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="var(--arc-a)" stopOpacity="0" />
            <stop offset="35%" stopColor="var(--arc-a)" stopOpacity="0.65" />
            <stop offset="68%" stopColor="var(--arc-b)" stopOpacity="0.45" />
            <stop offset="100%" stopColor="var(--arc-c)" stopOpacity="0" />
          </linearGradient>
          <linearGradient id="repolytixArc2" x1="100%" y1="0%" x2="0%" y2="100%">
            <stop offset="0%" stopColor="var(--arc-c)" stopOpacity="0" />
            <stop offset="45%" stopColor="var(--arc-b)" stopOpacity="0.55" />
            <stop offset="80%" stopColor="var(--arc-a)" stopOpacity="0.3" />
            <stop offset="100%" stopColor="var(--arc-a)" stopOpacity="0" />
          </linearGradient>
        </defs>
        <path
          className="arc-path arc-drift-a"
          d="M-120,620 C220,300 540,120 960,260 C1220,348 1340,210 1560,120"
          fill="none"
          stroke="url(#repolytixArc1)"
          strokeWidth="2.4"
        />
        <path
          className="arc-path arc-drift-b"
          d="M120,860 C460,510 720,250 1120,390 C1300,455 1410,360 1580,290"
          fill="none"
          stroke="url(#repolytixArc2)"
          strokeWidth="1.6"
        />
        <ellipse
          className="arc-ring"
          cx="730"
          cy="410"
          rx="420"
          ry="210"
          transform="rotate(-14 730 410)"
          fill="none"
          stroke="url(#repolytixArc1)"
          strokeWidth="1.15"
        />
      </svg>
      <canvas ref={canvasRef} className="ambient-canvas" />
    </div>
  );
}

