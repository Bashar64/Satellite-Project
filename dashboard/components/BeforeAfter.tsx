"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { Example, ExampleBuilding } from "@/lib/data";

type Mode = "side" | "slider" | "blink";
type Outline = "check" | "t" | "b" | "f" | "none";
type Jump = "gained" | "missed" | "false";

const MODES: { key: Mode; label: string }[] = [
  { key: "side", label: "Side by side" },
  { key: "blink", label: "Blink" },
  { key: "slider", label: "Slider" },
];
const OUTLINES: { key: Outline; label: string }[] = [
  { key: "check", label: "Fine-tuned vs experts" },
  { key: "t", label: "Experts" },
  { key: "b", label: "Original model" },
  { key: "f", label: "Fine-tuned model" },
  { key: "none", label: "None" },
];
const NAMES = ["no building found", "intact", "damaged", "destroyed"];
// outline colours chosen to read on top of satellite photos
const ON_PHOTO = { intact: "rgba(255,255,255,0.75)", damaged: "#ff9a8f", destroyed: "#ff1f3d", missed: "#ffffff" };

interface Geo extends ExampleBuilding {
  cx: number;
  cy: number;
  r: number;
  path: string;
}

function geo(b: ExampleBuilding): Geo {
  const xs = b.pts.map((p) => p[0]);
  const ys = b.pts.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  return { ...b, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, r: Math.max(x1 - x0, y1 - y0), path: b.pts.map((p) => p.join(",")).join(" ") };
}

const dmg = (c: number) => c >= 2;

function style(b: Geo, outline: Outline): { stroke: string; dash?: string; width: number } | null {
  if (outline === "none") return null;
  if (outline === "check") {
    if (dmg(b.t) && dmg(b.f)) return { stroke: ON_PHOTO.destroyed, width: 2.5 };
    if (dmg(b.t) && !dmg(b.f)) return { stroke: ON_PHOTO.missed, dash: "5 3", width: 2.5 };
    if (!dmg(b.t) && dmg(b.f)) return { stroke: "#ffd23f", dash: "2 3", width: 2.5 };
    return null;
  }
  const c = b[outline];
  if (c === 0) return { stroke: "rgba(255,255,255,0.8)", dash: "1 3", width: 1.2 };
  if (c === 1) return { stroke: ON_PHOTO.intact, width: 1 };
  return { stroke: c === 2 ? ON_PHOTO.damaged : ON_PHOTO.destroyed, width: 2.5 };
}

/** Where the damage is densest: the damaged building with the most damaged neighbours. */
function hotspot(bs: Geo[], size: number): [number, number] {
  const d = bs.filter((b) => dmg(b.t));
  if (!d.length) return [size / 2, size / 2];
  let best = d[0], n = -1;
  for (const a of d) {
    const k = d.filter((b) => Math.hypot(a.cx - b.cx, a.cy - b.cy) < size / 6).length;
    if (k > n) [best, n] = [a, k];
  }
  return [best.cx, best.cy];
}

interface PaneProps {
  ex: Example;
  bs: Geo[];
  when: "pre" | "post";
  view: [number, number, number];
  outline: Outline;
  selected: number | null;
  onSelect: (i: number) => void;
  onPan: (dx: number, dy: number) => void;
}

function Pane({ ex, bs, when, view, outline, selected, onSelect, onPan }: PaneProps) {
  const [x, y, s] = view;
  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const svg = useRef<SVGSVGElement>(null);
  return (
    <svg
      ref={svg}
      viewBox={`${x} ${y} ${s} ${s}`}
      className="block h-full w-full cursor-grab [touch-action:pan-y] active:cursor-grabbing"
      onPointerDown={(e) => {
        drag.current = { x: e.clientX, y: e.clientY, moved: false };
        (e.target as Element).setPointerCapture?.(e.pointerId);
      }}
      onPointerMove={(e) => {
        const d = drag.current;
        if (!d || !svg.current) return;
        const k = s / svg.current.getBoundingClientRect().width;
        const dx = e.clientX - d.x, dy = e.clientY - d.y;
        if (Math.abs(dx) + Math.abs(dy) > 3) d.moved = true;
        if (d.moved) {
          onPan(-dx * k, -dy * k);
          d.x = e.clientX;
          d.y = e.clientY;
        }
      }}
      onPointerUp={() => setTimeout(() => (drag.current = null), 0)}
    >
      <image href={`/data/examples/${ex.stem}_${when}.jpg`} width={ex.size} height={ex.size} />
      {bs.map((b, k) => {
        const st = style(b, outline);
        const sel = k === selected;
        if (!st && !sel) return null;
        const w = (st?.width ?? 2) * (s / ex.size) * 1.6;
        return (
          <g key={k} onClick={() => !drag.current?.moved && onSelect(k)} className="cursor-pointer">
            <polygon points={b.path} fill="transparent" stroke="rgba(0,0,0,0.55)" strokeWidth={w + 2.2 * (s / ex.size) * 1.6} />
            <polygon points={b.path} fill="transparent" stroke={st?.stroke ?? "#ffffff"} strokeWidth={w}
              strokeDasharray={st?.dash?.split(" ").map((v) => Number(v) * (s / ex.size) * 1.6).join(" ")} />
          </g>
        );
      })}
      {selected !== null && (
        <circle cx={bs[selected].cx} cy={bs[selected].cy} r={bs[selected].r * 0.75 + 8} fill="none" stroke="#ffffff"
          strokeWidth={2 * (s / ex.size) * 1.6} />
      )}
    </svg>
  );
}

function Tag({ children, red }: { children: React.ReactNode; red?: boolean }) {
  return (
    <span className={`pointer-events-none absolute left-2 top-2 px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-wider text-paper ${red ? "bg-signal" : "bg-ink/85"}`}>
      {children}
    </span>
  );
}

function Pill<T extends string | number>({ items, value, onChange, dark }: {
  items: { key: T; label: string }[]; value: T; onChange: (v: T) => void; dark?: boolean;
}) {
  return (
    <div className="flex flex-wrap gap-1.5">
      {items.map((it) => (
        <button key={String(it.key)} onClick={() => onChange(it.key)}
          className={`border px-2.5 py-1.5 text-[13px] ${value === it.key
            ? dark ? "border-ink bg-ink text-paper" : "border-signal bg-signal text-paper"
            : "border-rule text-ink-2 hover:border-ink-3"}`}>
          {it.label}
        </button>
      ))}
    </div>
  );
}

function Verdict({ label, c, truth }: { label: string; c: number; truth?: number }) {
  const ok = truth === undefined ? null : dmg(c) === dmg(truth);
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-rule py-1.5 text-[14px] last:border-0">
      <span className="text-ink-2">{label}</span>
      <span className="font-semibold capitalize">
        {NAMES[c]}
        {ok !== null && <span className={`ml-2 text-xs font-semibold ${ok ? "text-ink-3" : "text-signal"}`}>{ok ? "right call" : "wrong call"}</span>}
      </span>
    </div>
  );
}

export default function BeforeAfter({ examples }: { examples: Example[] }) {
  const [i, setI] = useState(0);
  const [mode, setMode] = useState<Mode>("side");
  const [outline, setOutline] = useState<Outline>("check");
  const [zoom, setZoom] = useState(2);
  const [center, setCenter] = useState<[number, number]>([0, 0]);
  const [selected, setSelected] = useState<number | null>(null);
  const [split, setSplit] = useState(50);
  const [after, setAfter] = useState(true);
  const [cursor, setCursor] = useState<Record<Jump, number>>({ gained: -1, missed: -1, false: -1 });

  const ex = examples[i];
  const bs = useMemo(() => ex.buildings.map(geo), [ex]);
  const lists = useMemo(() => ({
    gained: bs.flatMap((b, k) => (dmg(b.t) && !dmg(b.b) && dmg(b.f) ? [k] : [])),
    missed: bs.flatMap((b, k) => (dmg(b.t) && !dmg(b.f) ? [k] : [])),
    false: bs.flatMap((b, k) => (!dmg(b.t) && dmg(b.f) ? [k] : [])),
  }), [bs]);

  useEffect(() => {
    setCenter(hotspot(bs, ex.size));
    setZoom(2);
    setSelected(null);
    setCursor({ gained: -1, missed: -1, false: -1 });
  }, [bs, ex.size]);

  useEffect(() => {
    if (mode !== "blink") return;
    const t = setInterval(() => setAfter((a) => !a), 1000);
    return () => clearInterval(t);
  }, [mode]);

  const s = ex.size / zoom;
  const clamp = (v: number) => Math.min(Math.max(v, 0), ex.size - s);
  const view: [number, number, number] = [clamp(center[0] - s / 2), clamp(center[1] - s / 2), s];
  const pan = (dx: number, dy: number) =>
    setCenter(([cx, cy]) => [Math.min(Math.max(cx + dx, s / 2), ex.size - s / 2), Math.min(Math.max(cy + dy, s / 2), ex.size - s / 2)]);
  const focus = (k: number) => {
    setSelected(k);
    setCenter([bs[k].cx, bs[k].cy]);
    setZoom((z) => Math.max(z, 4));
  };
  const jump = (j: Jump) => {
    const l = lists[j];
    if (!l.length) return;
    const n = (cursor[j] + 1) % l.length;
    setCursor({ ...cursor, [j]: n });
    focus(l[n]);
  };

  const pane = (when: "pre" | "post") => (
    <Pane ex={ex} bs={bs} when={when} view={view} outline={outline} selected={selected}
      onSelect={(k) => setSelected(k)} onPan={pan} />
  );
  const sel = selected !== null ? bs[selected] : null;
  const counts = {
    found_base: bs.filter((b) => dmg(b.t) && dmg(b.b)).length,
    found_best: bs.filter((b) => dmg(b.t) && dmg(b.f)).length,
    false_best: lists.false.length,
    damaged: bs.filter((b) => dmg(b.t)).length,
  };

  return (
    <div className="grid gap-8 xl:grid-cols-[minmax(0,1fr)_360px]">
      <div className="min-w-0">
        {/* controls */}
        <div className="mb-4 flex flex-wrap items-center gap-x-6 gap-y-3">
          <Pill items={examples.map((e, k) => ({ key: k, label: `Area ${String.fromCharCode(65 + k)}` }))} value={i} onChange={setI} />
          <Pill items={MODES} value={mode} onChange={setMode} dark />
          <div className="flex items-center gap-1.5 text-[13px] text-ink-2">
            Zoom
            <Pill items={[{ key: 1, label: "1×" }, { key: 2, label: "2×" }, { key: 4, label: "4×" }]} value={zoom} onChange={setZoom} dark />
          </div>
        </div>

        {/* images */}
        {mode === "side" && (
          <div className="grid gap-2 sm:grid-cols-2">
            <div className="relative aspect-square overflow-hidden bg-wash">{pane("pre")}<Tag>Before the earthquake</Tag></div>
            <div className="relative aspect-square overflow-hidden bg-wash">{pane("post")}<Tag red>After · {ex.date}</Tag></div>
          </div>
        )}
        {mode === "blink" && (
          <div className="relative mx-auto aspect-square max-w-[760px] overflow-hidden bg-wash">
            <div className={after ? "hidden" : "h-full"}>{pane("pre")}</div>
            <div className={after ? "h-full" : "hidden"}>{pane("post")}</div>
            <Tag red={after}>{after ? `After · ${ex.date}` : "Before"}</Tag>
          </div>
        )}
        {mode === "slider" && (
          <div className="mx-auto max-w-[760px]">
            <div className="relative aspect-square overflow-hidden bg-wash">
              <div className="absolute inset-0">{pane("post")}</div>
              <div className="pointer-events-none absolute inset-0" style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}>
                {pane("pre")}
              </div>
              <div className="pointer-events-none absolute inset-y-0 w-0.5 bg-paper" style={{ left: `${split}%` }} />
              <Tag>Before</Tag>
              <span className="pointer-events-none absolute right-2 top-2 bg-signal px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-wider text-paper">After</span>
            </div>
            <input type="range" min={0} max={100} value={split} onChange={(e) => setSplit(Number(e.target.value))}
              className="scrub mt-3" aria-label="Slide between before and after" />
          </div>
        )}

        <div className="mt-3 flex flex-wrap items-center justify-between gap-3 text-[13px] text-ink-3">
          <span>Drag to move around · click an outline for its verdicts</span>
          <span>About {Math.round(320 / zoom)} m across</span>
        </div>
      </div>

      {/* side panel */}
      <aside className="flex flex-col gap-6">
        <dl className="grid grid-cols-2 gap-x-4 gap-y-4 border-y border-rule py-4">
          <div>
            <dt className="text-xs text-ink-3">Damaged, per experts</dt>
            <dd className="num font-serif text-3xl">{counts.damaged}</dd>
          </div>
          <div>
            <dt className="text-xs text-ink-3">False alarms (fine-tuned)</dt>
            <dd className="num font-serif text-3xl text-ink-2">{counts.false_best}</dd>
          </div>
          <div>
            <dt className="text-xs text-ink-3">Found by original</dt>
            <dd className="num font-serif text-3xl text-baseline">{counts.found_base}</dd>
          </div>
          <div>
            <dt className="text-xs text-ink-3">Found by fine-tuned</dt>
            <dd className="num font-serif text-3xl text-signal">{counts.found_best}</dd>
          </div>
        </dl>

        <div>
          <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-ink-3">Show me</div>
          <div className="grid gap-1.5">
            {([
              ["gained", "Found only after fine-tuning"],
              ["missed", "Damage still missed"],
              ["false", "False alarm"],
            ] as [Jump, string][]).map(([j, label]) => (
              <button key={j} onClick={() => jump(j)} disabled={!lists[j].length}
                className="flex items-center justify-between border border-rule px-3 py-2 text-left text-[14px] hover:border-signal disabled:opacity-40">
                <span>{label}</span>
                <span className="num text-ink-3">
                  {cursor[j] >= 0 ? `${cursor[j] + 1} / ` : ""}{lists[j].length} →
                </span>
              </button>
            ))}
          </div>
        </div>

        <div className="min-h-[132px] bg-wash p-4">
          {sel ? (
            <>
              <div className="mb-1 text-xs font-semibold uppercase tracking-wider text-ink-3">Selected building</div>
              <Verdict label="Experts" c={sel.t} />
              <Verdict label="Original model" c={sel.b} truth={sel.t} />
              <Verdict label="Fine-tuned model" c={sel.f} truth={sel.t} />
            </>
          ) : (
            <p className="text-[14px] leading-relaxed text-ink-2">
              Pick one of the buttons above, or click any outline on the photos, to see what the experts and both models said
              about that building.
            </p>
          )}
        </div>

        <div>
          <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-ink-3">Outlines</div>
          <Pill items={OUTLINES} value={outline} onChange={setOutline} dark />
          <ul className="mt-3 space-y-1.5 text-[13px] text-ink-2">
            {outline === "check" ? (
              <>
                <li className="flex items-center gap-2"><Swatch c={ON_PHOTO.destroyed} />Damage found</li>
                <li className="flex items-center gap-2"><Swatch c="#ffffff" dash />Damage missed</li>
                <li className="flex items-center gap-2"><Swatch c="#ffd23f" dash />False alarm</li>
              </>
            ) : outline === "none" ? null : (
              <>
                <li className="flex items-center gap-2"><Swatch c={ON_PHOTO.intact} />Intact</li>
                <li className="flex items-center gap-2"><Swatch c={ON_PHOTO.damaged} />Damaged</li>
                <li className="flex items-center gap-2"><Swatch c={ON_PHOTO.destroyed} />Destroyed</li>
              </>
            )}
          </ul>
        </div>

        <p className="text-[13px] leading-relaxed text-ink-3">
          What to look for: collapsed buildings lose their sharp roof edges and shadows and turn into grey rubble, often
          spilling into the street. Partial damage rarely shows from above. The after photo was taken {ex.off_nadir.toFixed(0)}°
          off vertical, so tall buildings lean and their roofs sit a few metres away from the outlines, which are traced on
          the before photo.
        </p>
      </aside>
    </div>
  );
}

function Swatch({ c, dash }: { c: string; dash?: boolean }) {
  return (
    <span className="inline-block h-3.5 w-5 bg-[#4a4a4a]" style={{ boxShadow: "inset 0 0 0 1px #2a2a2a" }}>
      <span className="m-[3px] block h-2 w-3.5" style={{ border: `2px ${dash ? "dashed" : "solid"} ${c}` }} />
    </span>
  );
}
