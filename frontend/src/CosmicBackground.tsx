import { useEffect, useRef } from "react";

interface Props {
  subtle?: boolean;
}

/**
 * Animated cosmic obsidian-violet backdrop with drifting starlight particles,
 * breathing nebula glows, and layered sweeping violet silk waves.
 */
export function CosmicBackground({ subtle = false }: Props) {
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

    interface Star {
      x: number;
      y: number;
      vx: number;
      vy: number;
      r: number;
      alpha: number;
      hue: number;
      phase: number;
    }

    let stars: Star[] = [];

    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;
      canvas!.width = Math.floor(width * dpr);
      canvas!.height = Math.floor(height * dpr);
      canvas!.style.width = `${width}px`;
      canvas!.style.height = `${height}px`;
      ctx!.setTransform(dpr, 0, 0, dpr, 0, 0);

      const count = subtle ? 38 : 68;
      stars = Array.from({ length: count }, (_, i) => ({
        x: Math.random() * width,
        y: Math.random() * height,
        vx: (Math.random() - 0.5) * 0.22,
        vy: -0.06 - Math.random() * 0.14,
        r: Math.random() * 1.5 + 0.5,
        alpha: 0.25 + Math.random() * 0.55,
        hue: i % 3 === 0 ? 215 : i % 3 === 1 ? 268 : 292,
        phase: Math.random() * Math.PI * 2,
      }));
    }

    function draw(time: number) {
      ctx!.clearRect(0, 0, width, height);
      for (const s of stars) {
        if (!prefersReduced) {
          s.x += s.vx;
          s.y += s.vy;
          if (s.y < -6) {
            s.y = height + 6;
            s.x = Math.random() * width;
          }
          if (s.x < -6) s.x = width + 6;
          if (s.x > width + 6) s.x = -6;
        }

        const twinkle = prefersReduced
          ? 1
          : 0.65 + 0.35 * Math.sin(time * 0.0018 + s.phase);
        const a = s.alpha * twinkle * (subtle ? 0.5 : 1);

        ctx!.beginPath();
        ctx!.arc(s.x, s.y, s.r, 0, Math.PI * 2);
        ctx!.fillStyle = `hsla(${s.hue}, 90%, 76%, ${a})`;
        ctx!.fill();
      }

      if (!prefersReduced) {
        animId = window.requestAnimationFrame(draw);
      }
    }

    resize();
    draw(0);
    window.addEventListener("resize", resize);

    return () => {
      window.removeEventListener("resize", resize);
      if (animId) window.cancelAnimationFrame(animId);
    };
  }, [subtle]);

  return (
    <div className={`cosmic-bg ${subtle ? "subtle" : ""}`} aria-hidden="true">
      <div className="nebula nebula-left" />
      <div className="nebula nebula-right" />
      <div className="nebula nebula-center" />
      <canvas ref={canvasRef} className="star-canvas" />

      {/* Drifting bottom luminous silk waves */}
      <svg
        className="silk-waves"
        viewBox="0 0 1440 320"
        preserveAspectRatio="none"
      >
        <defs>
          <linearGradient id="waveGrad1" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#6d28d9" stopOpacity="0.05" />
            <stop offset="30%" stopColor="#9333ea" stopOpacity="0.52" />
            <stop offset="65%" stopColor="#4f46e5" stopOpacity="0.38" />
            <stop offset="100%" stopColor="#a855f7" stopOpacity="0.08" />
          </linearGradient>
          <linearGradient id="waveGrad2" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#a855f7" stopOpacity="0.22" />
            <stop offset="45%" stopColor="#c084fc" stopOpacity="0.72" />
            <stop offset="80%" stopColor="#6366f1" stopOpacity="0.45" />
            <stop offset="100%" stopColor="#3b82f6" stopOpacity="0.14" />
          </linearGradient>
          <linearGradient id="waveFill1" x1="0%" y1="0%" x2="0%" y2="100%">
            <stop offset="0%" stopColor="#7c3aed" stopOpacity="0.28" />
            <stop offset="100%" stopColor="#070512" stopOpacity="0" />
          </linearGradient>
          <linearGradient id="waveFill2" x1="0%" y1="0%" x2="0%" y2="100%">
            <stop offset="0%" stopColor="#a855f7" stopOpacity="0.22" />
            <stop offset="100%" stopColor="#070512" stopOpacity="0" />
          </linearGradient>
        </defs>

        <g className="wave-layer wave-slow">
          <path
            d="M-240,180 C120,90 360,260 720,165 C1080,70 1320,245 1680,150 L1680,340 L-240,340 Z"
            fill="url(#waveFill1)"
          />
          <path
            d="M-240,180 C120,90 360,260 720,165 C1080,70 1320,245 1680,150"
            fill="none"
            stroke="url(#waveGrad1)"
            strokeWidth="2.2"
          />
        </g>

        <g className="wave-layer wave-mid">
          <path
            d="M-240,210 C180,295 440,115 800,215 C1140,305 1380,120 1680,205 L1680,340 L-240,340 Z"
            fill="url(#waveFill2)"
          />
          <path
            d="M-240,210 C180,295 440,115 800,215 C1140,305 1380,120 1680,205"
            fill="none"
            stroke="url(#waveGrad2)"
            strokeWidth="2"
          />
        </g>

        <g className="wave-layer wave-fast">
          <path
            d="M-240,250 C140,165 460,300 780,235 C1100,170 1380,285 1680,215"
            fill="none"
            stroke="url(#waveGrad2)"
            strokeWidth="1.2"
            opacity="0.65"
          />
        </g>
      </svg>

      {/* Subtle top-left curved ribbon */}
      <svg
        className="top-ribbon"
        viewBox="0 0 600 400"
        preserveAspectRatio="none"
      >
        <path
          d="M-40,30 C160,10 190,220 40,370"
          fill="none"
          stroke="url(#waveGrad2)"
          strokeWidth="1.4"
          opacity="0.38"
        />
        <path
          d="M-20,-20 C240,20 260,260 120,410"
          fill="none"
          stroke="url(#waveGrad1)"
          strokeWidth="1.1"
          opacity="0.28"
        />
      </svg>
    </div>
  );
}

