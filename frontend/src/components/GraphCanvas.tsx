import { memo, useLayoutEffect, useRef, useState, useMemo } from "react";
import { select } from "d3-selection";
import "d3-transition";
import { zoom, zoomIdentity, ZoomBehavior } from "d3-zoom";
import { Minus, Plus, Scan, Pause, Play, Maximize2, Minimize2, RotateCcw } from "lucide-react";
import type { GraphNode, GraphEdge } from "../api";

interface Props {
  nodes: GraphNode[];
  edges: GraphEdge[];
  cycles: Set<string>;
  focus: string | null;
  selected: string | null;
  choose: (id: string | null) => void;
}
interface Point {
  x: number;
  y: number;
  node: GraphNode;
}
const WIDTH = 850;
const HEIGHT = 500;

function layout(nodes: GraphNode[], edges: GraphEdge[], focus: string | null) {
  const points = new Map<string, Point>();
  let height = HEIGHT;
  let width = WIDTH;
  const add = (node: GraphNode, x: number, y: number) => points.set(node.node_id, { node, x, y });
  if (focus) {
    const incoming = new Set(edges.filter((e) => e.target_id === focus).map((e) => e.source_id));
    const outgoing = new Set(edges.filter((e) => e.source_id === focus).map((e) => e.target_id));
    const left = nodes.filter((n) => n.node_id !== focus && incoming.has(n.node_id));
    const right = nodes.filter((n) => n.node_id !== focus && !incoming.has(n.node_id) && outgoing.has(n.node_id));
    height = Math.max(HEIGHT, Math.max(left.length, right.length) * 46 + 38);
    const center = nodes.find((n) => n.node_id === focus);
    if (center) add(center, WIDTH / 2, height / 2);
    [left, right].forEach((col, i) =>
      col.forEach((n, j) => add(n, i ? 723 : 127, height / 2 + (j - (col.length - 1) / 2) * 46)),
    );
  } else {
    // Space concentric rings according to the actual number of vertices.
    const groups = [nodes.filter((n) => n.is_internal), nodes.filter((n) => !n.is_internal)];
    const inner = Math.max(180, groups[0].length * 13);
    const outer = groups[1].length ? Math.max(inner + 135, groups[1].length * 13) : inner;
    width = outer * 2 + 260;
    height = outer * 2 + 120;
    groups.forEach((group, i) =>
      group.forEach((n, j) => {
        const a = (j * Math.PI * 2) / group.length - Math.PI / 2;
        const radius = i ? outer : inner;
        add(n, width / 2 + radius * Math.cos(a), height / 2 + radius * Math.sin(a));
      }),
    );
  }
  const links = focus ? edges.filter((e) => e.source_id === focus || e.target_id === focus) : edges;
  return { points, width, height, links };
}

type Coordinates = Pick<Point, "x" | "y">;
interface Drag {
  pointer: number;
  id: string;
  start: Coordinates;
  offset: Coordinates;
  moved: boolean;
}

// Convert client pixels through the SVG viewBox and the current pan/zoom transform.
function graphPosition(event: React.PointerEvent<SVGGElement>) {
  const parent = event.currentTarget.parentNode as SVGGElement;
  const transform = parent.getScreenCTM();
  if (!transform) return null;
  return new DOMPoint(event.clientX, event.clientY).matrixTransform(transform.inverse());
}

function Camera({
  children,
  width,
  height,
  origin,
  reset,
}: {
  reset: () => void;
  children: React.ReactNode;
  width: number;
  height: number;
  origin: string;
}) {
  const canvas = useRef<SVGSVGElement>(null);
  const layer = useRef<SVGGElement>(null);
  const behavior = useRef<ZoomBehavior<SVGSVGElement, unknown>>();
  const [scale, setScale] = useState(1);
  const [expanded, setExpanded] = useState(false);
  useLayoutEffect(() => {
    if (!expanded) return;
    const close = (event: KeyboardEvent) => {
      if (event.key === "Escape") setExpanded(false);
    };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [expanded]);
  const [paused, setPaused] = useState(false);
  useLayoutEffect(() => {
    const element = canvas.current!;
    const observer = new IntersectionObserver(([entry]) => {
      element.classList.toggle("offscreen", !entry.isIntersecting);
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  useLayoutEffect(() => {
    const svg = select(canvas.current!);
    const handler = zoom<SVGSVGElement, unknown>()
      .filter((event) => {
        if (event.type === "wheel") return true;
        return !event.ctrlKey && !event.button && !event.target.closest(".graph-node");
      })
      .scaleExtent([0.45, 10])
      .clickDistance(5)
      .extent([
        [0, 0],
        [width, height],
      ])
      .translateExtent([
        [-width * 0.65, -height * 0.65],
        [width * 1.65, height * 1.65],
      ])
      .duration(window.matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 300)
      .on("zoom", (event) => {
        layer.current?.setAttribute("transform", event.transform.toString());
        setScale(event.transform.k);
      });
    behavior.current = handler;
    // Start near the focused module on small displays. Fit always restores the entire layout.
    const rect = canvas.current!.getBoundingClientRect();
    const ratio = Math.min(rect.width / width, rect.height / height);
    const initial = origin ? Math.min(3, Math.max(1, 0.74 / Math.max(ratio, 0.01))) : 1;
    svg.call(handler).call(
      handler.transform,
      zoomIdentity
        .translate(width / 2, height / 2)
        .scale(initial)
        .translate(-width / 2, -height / 2),
    );
    return () => {
      svg.interrupt().on(".zoom", null);
    };
  }, [width, height, origin]);
  function change(factor: number) {
    const svg = select(canvas.current!).interrupt();
    const handler = behavior.current!;
    const motion = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const target = motion ? svg.transition().duration(275) : svg;
    if (factor === 0) handler.transform(target, zoomIdentity);
    else handler.scaleBy(target, factor);
  }
  return (
    <div className={"glass-panel graph-canvas-wrap" + (paused ? " paused" : "") + (expanded ? " expanded" : "")}>
      <svg
        ref={canvas}
        viewBox={`0 0 ${width} ${height}`}
        className="graph-svg"
        aria-label="Interactive dependency map"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "+" || e.key === "=") change(1.35);
          if (e.key === "-") change(1 / 1.35);
          if (e.key === "0") change(0);
        }}
      >
        <defs>
          <marker id="tip" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M0 0L10 5L0 10Z" fill="var(--indigo)" />
          </marker>
        </defs>
        <g ref={layer}>{children}</g>
      </svg>
      <div className="camera">
        <button aria-label="Zoom out" disabled={scale <= 0.45} onClick={() => change(1 / 1.35)}>
          <Minus size={16} />
        </button>
        <button title="Reset zoom" onClick={() => change(0)}>
          {Math.round(scale * 100)}%
        </button>
        <button aria-label="Zoom in" disabled={scale >= 10} onClick={() => change(1.35)}>
          <Plus size={16} />
        </button>
        <button aria-label="Fit graph" onClick={() => change(0)}>
          <Scan size={16} />
        </button>
        <button
          aria-label="Reset node positions"
          title="Reset node positions"
          onClick={() => {
            reset();
            change(0);
          }}
        >
          <RotateCcw size={15} />
        </button>
        <button
          aria-label={expanded ? "Exit expanded view" : "Expand graph"}
          onClick={() => setExpanded(!expanded)}
        >
          {expanded ? <Minimize2 size={15} /> : <Maximize2 size={15} />}
        </button>
        <button aria-label={paused ? "Play animation" : "Pause animation"} onClick={() => setPaused(!paused)}>
          {paused ? <Play size={14} /> : <Pause size={14} />}
        </button>
      </div>
    </div>
  );
}

// Preserve unchanged paths during a drag. Only incident edges need new geometry.
const Connection = memo(function Connection({
  e,
  i,
  a,
  b,
  focus,
  selected,
  animate,
}: {
  e: GraphEdge;
  i: number;
  a: Point;
  b: Point;
  focus: string | null;
  selected: string | null;
  animate: boolean;
}) {
  const active = !selected || e.source_id === selected || e.target_id === selected;
  const dx = b.x - a.x,
    dy = b.y - a.y;
  const angle = Math.atan2(dy, dx);
  // Dock on the top/bottom when cards are dragged into the same column.
  const vertical = focus && Math.abs(dx) < 224 && Math.abs(dy) > 40;
  const ox = focus ? (vertical ? 0 : Math.sign(dx) * 112) : Math.cos(angle) * 12;
  const oy = focus ? (vertical ? Math.sign(dy) * 20 : 0) : Math.sin(angle) * 12;
  const x = a.x + ox,
    y = a.y + oy,
    tx = b.x - ox,
    ty = b.y - oy;
  const mid = (x + tx) / 2,
    midY = (y + ty) / 2;
  const offset = tx > x ? 7 : -7;
  const d =
    a === b
      ? `M${a.x - 10} ${a.y - (focus ? 20 : 5)}c-32 -60 52 -60 20 0`
      : vertical
        ? `M${x} ${y} C${x + 7 * Math.sign(dy)} ${midY},${tx + 7 * Math.sign(dy)} ${midY},${tx} ${ty}`
        : focus
          ? `M${x} ${y} C${mid} ${y + offset},${mid} ${ty + offset},${tx} ${ty}`
          : `M${x} ${y} Q${mid - 15 * Math.sin(angle)} ${midY + 15 * Math.cos(angle)} ${tx} ${ty}`;
  const color =
    selected && active ? (e.target_id === selected ? "var(--signal)" : "var(--success)") : "var(--indigo)";
  return (
    <g
      fill="none"
      opacity={active ? 1 : 0.055}
      className={selected && active ? "connection traced" : "connection"}
    >
      <path
        d={d}
        stroke={color}
        strokeWidth={selected && active ? 3 : 1.6}
        opacity={selected && active ? 0.85 : 0.32}
        markerEnd="url(#tip)"
      />
      {active && (selected || animate) && (
        <path
          className="traffic"
          pathLength={100}
          d={d}
          stroke={color}
          strokeWidth={focus ? 4 : 3}
          strokeLinecap="round"
          style={{ animationDelay: -i * 0.37 + "s" }}
        />
      )}
    </g>
  );
});

export function GraphCanvas({ nodes, edges, cycles, focus, selected, choose }: Props) {
  const {
    points: initial,
    width,
    height,
    links,
  } = useMemo(() => layout(nodes, edges, focus), [nodes, edges, focus]);
  const [positions, setPositions] = useState(new Map<string, Coordinates>());
  const drag = useRef<Drag | null>(null);
  const suppressClick = useRef(false);
  const frame = useRef(0);
  const pending = useRef<Coordinates | null>(null);
  useLayoutEffect(
    () => () => {
      cancelAnimationFrame(frame.current);
      frame.current = 0;
      pending.current = null;
    },
    [focus],
  );
  const [dragging, setDragging] = useState<string | null>(null);

  // Keep manual placements separate for the network and each focused module.
  const keyFor = (id: string) => JSON.stringify([focus, id]);
  const points = new Map<string, Point>();
  for (const [id, point] of initial) {
    const pos = positions.get(keyFor(id));
    points.set(id, pos ? { ...point, ...pos } : point);
  }
  function reset() {
    setPositions((prev) => {
      const next = new Map(prev);
      for (const id of points.keys()) next.delete(keyFor(id));
      return next;
    });
  }
  function move(id: string, x: number, y: number) {
    const marginX = focus ? 112 : 14,
      marginY = focus ? 21 : 14;
    const position = {
      x: Math.max(marginX, Math.min(width - marginX, x)),
      y: Math.max(marginY, Math.min(height - marginY, y)),
    };
    setPositions((prev) => new Map(prev).set(keyFor(id), position));
  }
  function begin(event: React.PointerEvent<SVGGElement>, id: string, point: Coordinates) {
    if (event.button !== 0 || !event.isPrimary || drag.current) return;
    const cursor = graphPosition(event);
    if (!cursor) return;
    select(event.currentTarget.ownerSVGElement!).interrupt();
    suppressClick.current = false;
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = {
      id,
      pointer: event.pointerId,
      start: { x: event.clientX, y: event.clientY },
      offset: { x: cursor.x - point.x, y: cursor.y - point.y },
      moved: false,
    };
  }
  function track(event: React.PointerEvent<SVGGElement>) {
    const gesture = drag.current;
    if (!gesture || gesture.pointer !== event.pointerId) return;
    if (!gesture.moved) {
      if (Math.hypot(event.clientX - gesture.start.x, event.clientY - gesture.start.y) < 4) return;
      gesture.moved = true;
      suppressClick.current = true;
      setDragging(gesture.id);
    }
    const cursor = graphPosition(event);
    if (!cursor) return;
    pending.current = { x: cursor.x - gesture.offset.x, y: cursor.y - gesture.offset.y };
    if (!frame.current) frame.current = requestAnimationFrame(flushMove);
  }
  function flushMove() {
    const point = pending.current;
    if (point && drag.current) move(drag.current.id, point.x, point.y);
    pending.current = null;
    frame.current = 0;
  }
  function finish(event: React.PointerEvent<SVGGElement>) {
    if (drag.current?.pointer !== event.pointerId) return;
    cancelAnimationFrame(frame.current);
    flushMove();
    drag.current = null;
    setDragging(null);
  }
  const connected = new Set<string>();
  for (const e of links)
    if (e.source_id === selected || e.target_id === selected) {
      connected.add(e.source_id);
      connected.add(e.target_id);
    }

  if (!points.size)
    return <div className="glass-panel empty-inline tall">No matches. Try clearing the filters.</div>;
  return (
    <Camera reset={reset} width={width} height={height} origin={focus ?? ""}>
      {links.map((e, i) => {
        const a = points.get(e.source_id),
          b = points.get(e.target_id);
        if (!a || !b) return null;
        return (
          <Connection
            key={e.source_id + ":" + e.target_id + i}
            e={e}
            i={i}
            a={a}
            b={b}
            focus={focus}
            selected={selected}
            animate={i % Math.ceil(links.length / 30) === 0}
          />
        );
      })}
      {Array.from(points, ([id, { node, x, y }], i) => {
        const active = id === selected;
        const color = cycles.has(id)
          ? "var(--danger)"
          : node.is_internal
            ? "var(--blue)"
            : node.dependency_kind === "external"
              ? "var(--violet)"
              : "var(--success)";
        const name = node.name;
        const toggle = () => choose(active ? null : id);
        return (
          <g
            key={id}
            transform={`translate(${x} ${y})`}
            className={[
              "graph-node",
              dragging === id ? "moving" : "",
              active ? "picked" : connected.has(id) ? "neighbor" : "",
            ].join(" ")}
            onPointerDown={(event) => begin(event, id, { x, y })}
            onPointerMove={track}
            onPointerUp={finish}
            onLostPointerCapture={finish}
            onPointerCancel={finish}
            role="button"
            tabIndex={0}
            aria-pressed={active}
            aria-label={id}
            onClick={(event) => {
              if (!event.detail || !suppressClick.current) toggle();
              suppressClick.current = false;
            }}
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                choose(null);
                return;
              }
              if (e.key.startsWith("Arrow")) {
                e.preventDefault();
                const step = e.shiftKey ? 25 : 6;
                move(
                  id,
                  x + (e.key === "ArrowLeft" ? -step : e.key === "ArrowRight" ? step : 0),
                  y + (e.key === "ArrowUp" ? -step : e.key === "ArrowDown" ? step : 0),
                );
                return;
              }
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                toggle();
              }
            }}
            opacity={selected && !active && !connected.has(id) && dragging !== id ? 0.14 : 1}
          >
            <title>{id}</title>
            <g
              key={focus ?? "network"}
              className="vertex"
              style={{ animationDelay: Math.min(i * 22, 380) + "ms" }}
            >
              {!focus && (
                <circle
                  className="node-halo"
                  r={active ? 21 : 16}
                  fill={color}
                  stroke={color}
                  fillOpacity=".16"
                  strokeWidth="1.5"
                />
              )}
              {focus && (
                <rect
                  x="-112"
                  y="-20"
                  width="224"
                  height="40"
                  rx="12"
                  fill={active ? "var(--primary-bg)" : "var(--glass-strong)"}
                  stroke={active ? "var(--signal)" : "var(--border-strong)"}
                  strokeWidth={active ? 2 : 1}
                />
              )}
              <circle
                cx={focus ? -94 : 0}
                r={focus ? 6 : active ? 13 : 10}
                fill={color}
                stroke={active ? "var(--rim)" : "var(--paper)"}
                strokeWidth="2"
              />
              <text
                className={
                  focus
                    ? "vertex-name"
                    : points.size > 65 && !active && !connected.has(id)
                      ? "node-label hover-only"
                      : "node-label"
                }
                x={focus ? -80 : 0}
                y={focus ? 5 : 26}
                textAnchor={focus ? "start" : "middle"}
                fill={active && focus ? "var(--primary-fg)" : "var(--text)"}
              >
                {focus ? (
                  name.length > 18 ? (
                    "…" + name.slice(-17)
                  ) : (
                    name
                  )
                ) : name.length > 14 ? (
                  <>
                    <tspan className="short-name">{"…" + name.slice(-13)}</tspan>
                    <tspan className="full-name">{name}</tspan>
                  </>
                ) : (
                  name
                )}
              </text>
            </g>
          </g>
        );
      })}
    </Camera>
  );
}
