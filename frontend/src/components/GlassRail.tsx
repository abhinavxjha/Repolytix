import { useLayoutEffect, useRef, ReactNode } from "react";

/** Measure the actual label width, including after font loads and breakpoint changes. */
export function GlassRail({ children, current, label }: { children: ReactNode; current: string; label: string }) {
  const nav = useRef<HTMLElement>(null);
  useLayoutEffect(() => {
    const root = nav.current!;
    const button = root.querySelector<HTMLElement>('[aria-current="page"]')!;
    const update = () => {
      root.style.setProperty("--left", button.offsetLeft + "px");
      root.style.setProperty("--top", button.offsetTop + "px");
      root.style.setProperty("--width", button.offsetWidth + "px");
      root.style.setProperty("--height", button.offsetHeight + "px");
    };
    update();
    const watch = new ResizeObserver(update);
    watch.observe(root);
    root.querySelectorAll("button").forEach((b) => watch.observe(b));
    return () => watch.disconnect();
  }, [current]);
  return (
    <nav
      ref={nav}
      className="tab-rail no-print"
      aria-label={label}
      onKeyDown={(e) => {
        const buttons = Array.from(e.currentTarget.querySelectorAll("button"));
        const pos = buttons.indexOf(e.target as HTMLButtonElement);
        const next = (
          { ArrowLeft: pos - 1, ArrowRight: pos + 1, Home: 0, End: buttons.length - 1 } as Record<string, number>
        )[e.key];
        if (pos < 0 || next === undefined) return;
        e.preventDefault();
        const target = buttons[(next + buttons.length) % buttons.length];
        target.focus();
        target.click();
      }}
    >
      <span className="liquid-slider" aria-hidden="true" />
      {children}
    </nav>
  );
}
