import { memo, useLayoutEffect, useRef, useState } from "react";
import { GitBranch, GitCommitHorizontal, GitMerge } from "lucide-react";

// Decorative commit lanes. Positions are in CSS pixels so terminals stay round on every screen.
export const AmbientBackground = memo(function AmbientBackground({ subtle }: { subtle?: boolean }) {
  const host = useRef<HTMLDivElement>(null);
  const [{ w, h }, setSize] = useState({ w: 1440, h: 900 });
  useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) =>
      setSize({ w: entry.contentRect.width, h: entry.contentRect.height }),
    );
    observer.observe(host.current!);
    return () => observer.disconnect();
  }, []);
  const compact = w < 900;
  const pitch = compact ? 18 : Math.min(36, w / 42);
  const baseline = h - (compact ? 66 : Math.min(132, h * 0.14));
  const corner = compact ? 38 : Math.min(w * 0.085, h * 0.14);
  const lx = w * (compact ? 0.055 : 0.078),
    rx = w - lx;
  const lanes = Array.from({ length: 7 }, (_, i) => {
    const x = lx + (2 - i) * pitch,
      y = baseline + (i - 2) * pitch,
      r = corner + i * pitch * 0.45;
    const end = rx - (2 - i) * pitch;
    const startY = compact ? baseline - 45 : h * (0.21 + 0.052 * (i % 3));
    const stopY = compact ? baseline - 83 : h * (0.11 + 0.065 * ((i + 1) % 4));
    const d = `M${x} ${startY} V${y - r} q0 ${r} ${r} ${r} H${end - r} q${r} 0 ${r} ${-r} V${stopY}`;
    return { x, y, end, d };
  });
  const left = lanes[2],
    right = lanes[1];
  const labels = [
    { x: left.x, y: h * 0.49, label: "feat/auth", Icon: GitBranch },
    { x: right.end, y: h * 0.36, label: "main", Icon: GitMerge },
    { x: w * 0.3, y: left.y, label: "a7f3c2d", Icon: GitCommitHorizontal },
    { x: w * 0.73, y: lanes[4].y, label: "fix/parser", Icon: GitBranch },
  ];
  return (
    <div ref={host} aria-hidden="true" className={subtle ? "history-field backdrop" : "history-field"}>
      <svg width="100%" height="100%">
        <defs>
          <linearGradient id="alloy" x1="0" y1="0" x2=".25" y2="1">
            <stop stopColor="#fff" />
            <stop offset=".45" stopColor="#bcc3d1" />
            <stop offset=".57" stopColor="#f7f9ff" />
            <stop offset="1" stopColor="#868f9f" />
          </linearGradient>
          <radialGradient id="signal" cx=".3" cy=".2" r=".85">
            <stop stopColor="#a4dcff" />
            <stop offset=".6" stopColor="#4178ff" />
            <stop offset="1" stopColor="#1744d1" />
          </radialGradient>
        </defs>
        {lanes.map(({ d }, i) => (
          <g key={i} fill="none" className="lane">
            <path d={d} stroke="var(--rail-light)" strokeWidth="5" transform="translate(1 2)" />
            <path d={d} stroke={i === 2 ? "var(--signal)" : "var(--rail)"} strokeWidth={i === 2 ? 3 : 2} />
          </g>
        ))}
        {!compact && (
          <g className="lane" fill="none" stroke="var(--rail)" strokeWidth="2.5">
            <path
              d={`M${lx} ${h * 0.49} c0 80 ${pitch * 2} 50 ${pitch * 2} 130 M${right.end} ${h * 0.36} c0 88 ${pitch * 2} 52 ${pitch * 2} 146`}
            />
            <path
              d={`M${w * 0.3} ${left.y} c95 0 80 ${pitch * 2} 180 ${pitch * 2} H${w * 0.73} c95 0 80 ${-pitch * 2} 180 ${-pitch * 2}`}
            />
          </g>
        )}
        {lanes.map(({ x, y, end }, i) => {
          const points = compact
            ? [[w * (0.18 + 0.11 * i), y]]
            : [
                [x, h * (0.415 + 0.08 * (i % 3))],
                [end, h * (0.49 + 0.069 * ((i + 1) % 3))],
                [w * (0.22 + i * 0.089), y],
                [w * (0.67 - i * 0.06), y],
              ];
          if (i === 3 && !compact) points.pop();
          return points.map(([cx, cy], j) => {
            // Leave the creator credit clear of partial commit markers.
            if (!subtle && Math.abs(cx - w / 2) < 184 && cy > h - 67) return null;
            const hot = i === 2;
            const size = compact ? 6 : hot ? 12 : 8;
            return (
              <g key={i + "." + j} className="terminal" style={{ animationDelay: (i + j) * 0.09 + "s" }}>
                <circle cx={cx} cy={cy + 2} r={size + 1} fill="#0c163730" />
                <circle cx={cx} cy={cy} r={size} fill="url(#alloy)" stroke="var(--rail-light)" />
                <circle cx={cx} cy={cy} r={size * 0.68} fill={hot ? "url(#signal)" : "var(--socket)"} />
                <circle cx={cx} cy={cy} r={size * 0.3} fill={hot ? "white" : "var(--rail)"} />
              </g>
            );
          });
        })}
      </svg>
      {/* Move three small highlights instead of repainting full-screen SVG strokes. */}
      {!subtle &&
        [0, 2, 4].map((i) => (
          <span
            key={i}
            className="packet"
            style={{
              offsetPath: `path("${lanes[i].d}")`,
              animationDelay: -i * 2.1 + "s",
              width: Math.min(48, w * 0.03),
            }}
          />
        ))}
      {!compact &&
        !subtle &&
        labels.map(({ x, y, label, Icon }, i) => (
          <span key={label} className="branch-tag" style={{ left: x, top: y, animationDelay: i * 0.2 + "s" }}>
            <Icon size={14} />
            {label}
          </span>
        ))}
    </div>
  );
});
