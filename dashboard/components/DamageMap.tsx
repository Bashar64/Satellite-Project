"use client";

import maplibregl, { type ExpressionSpecification } from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import { useEffect, useRef, useState } from "react";
import type { TourStop } from "@/lib/data";

const C = { found: "#c8102e", missed: "#161616", falseAlarm: "#ffffff", damaged: "#ef6b63", destroyed: "#a50f15" };
const NAMES = ["not seen as a building", "intact", "damaged", "destroyed"];

type View = "f" | "b" | "t";
const VIEWS: { key: View; label: string }[] = [
  { key: "f", label: "Fine-tuned model" },
  { key: "b", label: "Original model" },
  { key: "t", label: "Experts only" },
];

const dmg = (p: string): ExpressionSpecification => [">=", ["get", p], 2];

function paint(view: View) {
  if (view === "t") {
    return {
      filter: dmg("t"),
      fill: ["match", ["get", "t"], 3, C.destroyed, C.damaged] as ExpressionSpecification,
      line: "#ffffff",
      width: 0.6 as number | ExpressionSpecification,
    };
  }
  const caught = ["all", dmg("t"), dmg(view)] as ExpressionSpecification;
  const missed = ["all", dmg("t"), ["!", dmg(view)]] as ExpressionSpecification;
  return {
    filter: ["any", dmg("t"), dmg(view)] as ExpressionSpecification,
    fill: ["case", caught, C.found, missed, C.missed, C.falseAlarm] as ExpressionSpecification,
    line: ["case", ["any", caught, missed], "#ffffff", C.found] as ExpressionSpecification,
    width: ["case", ["any", caught, missed], 0.6, 2] as ExpressionSpecification,
  };
}

const TOWN = { antakya: "Antakya", islahiye: "Islahiye" } as Record<string, string>;

function Stat({ label, value, tone }: { label: string; value: number | string; tone?: "red" | "grey" }) {
  return (
    <div>
      <div className="text-xs text-ink-3">{label}</div>
      <div className={`num font-serif text-[28px] leading-tight ${tone === "red" ? "text-signal" : tone === "grey" ? "text-ink-2" : ""}`}>
        {value}
      </div>
    </div>
  );
}

function Key({ fill, outline, label }: { fill: string; outline?: string; label: string }) {
  return (
    <li className="flex items-center gap-2">
      <span className="inline-block h-3 w-3 shrink-0" style={{ background: fill, boxShadow: outline ? `inset 0 0 0 2px ${outline}` : undefined }} />
      {label}
    </li>
  );
}

export default function DamageMap({ stops }: { stops: TourStop[] }) {
  const box = useRef<HTMLDivElement>(null);
  const map = useRef<maplibregl.Map | null>(null);
  const [view, setView] = useState<View>("f");
  const [i, setI] = useState(0);
  const [ready, setReady] = useState(false);
  const stop = stops[i];

  useEffect(() => {
    if (!box.current) return;
    const m = new maplibregl.Map({
      container: box.current,
      style: "https://tiles.openfreemap.org/styles/positron",
      bounds: stops[0].bounds,
      fitBoundsOptions: { padding: 40 },
      attributionControl: { compact: true },
      // a guided map: moved only by the Previous / Next buttons
      interactive: true,
      dragPan: false,
      scrollZoom: false,
      boxZoom: false,
      dragRotate: false,
      keyboard: false,
      doubleClickZoom: false,
      touchZoomRotate: false,
      touchPitch: false,
    });
    m.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-left");
    m.on("load", () => {
      for (const l of m.getStyle().layers) {
        if (l.id.includes("building")) m.setLayoutProperty(l.id, "visibility", "none");
      }
      m.addSource("tiles", { type: "geojson", data: "/data/tiles.geojson" });
      m.addSource("buildings", { type: "geojson", data: "/data/buildings.geojson" });
      m.addLayer({ id: "tiles-all", type: "line", source: "tiles", paint: { "line-color": "#161616", "line-width": 0.6, "line-opacity": 0.25 } });
      m.addLayer({ id: "tile-now", type: "line", source: "tiles", filter: ["==", ["get", "stem"], ""],
        paint: { "line-color": "#c8102e", "line-width": 2.5 } });
      const p = paint("f");
      m.addLayer({ id: "bld-fill", type: "fill", source: "buildings", filter: p.filter, paint: { "fill-color": p.fill } });
      m.addLayer({ id: "bld-line", type: "line", source: "buildings", filter: p.filter,
        paint: { "line-color": p.line, "line-width": p.width } });
      m.on("click", "bld-fill", (e) => {
        const f = e.features?.[0];
        if (!f) return;
        const { t, b, f: ft } = f.properties as { t: number; b: number; f: number };
        new maplibregl.Popup({ closeButton: false, maxWidth: "260px" })
          .setLngLat(e.lngLat)
          .setHTML(`<div style="font-size:13px;line-height:1.55"><div>Experts: <b>${NAMES[t]}</b></div>
            <div>Original model: ${NAMES[b]}</div><div>Fine-tuned model: ${NAMES[ft]}</div></div>`)
          .addTo(m);
      });
      m.on("mouseenter", "bld-fill", () => (m.getCanvas().style.cursor = "pointer"));
      m.on("mouseleave", "bld-fill", () => (m.getCanvas().style.cursor = ""));
      setReady(true);
    });
    map.current = m;
    return () => m.remove();
  }, [stops]);

  useEffect(() => {
    const m = map.current;
    if (!m || !ready) return;
    const p = paint(view);
    for (const id of ["bld-fill", "bld-line"]) m.setFilter(id, p.filter);
    m.setPaintProperty("bld-fill", "fill-color", p.fill);
    m.setPaintProperty("bld-line", "line-color", p.line);
    m.setPaintProperty("bld-line", "line-width", p.width);
  }, [view, ready]);

  useEffect(() => {
    const m = map.current;
    if (!m || !ready) return;
    m.setFilter("tile-now", ["==", ["get", "stem"], stop.stem ?? ""]);
    m.setPaintProperty("tiles-all", "line-opacity", stop.kind === "overview" ? 0.35 : 0.12);
    m.fitBounds(stop.bounds, { padding: stop.kind === "overview" ? 40 : 70, duration: 1400, essential: true });
  }, [stop, ready]);

  const areaNo = stops.slice(0, i + 1).filter((s) => s.kind === "area" && s.town === stop.town).length;
  const found = view === "b" ? stop.found_base : stop.found_best;
  const falseAlarms = view === "b" ? stop.false_base : stop.false_best;
  const model = view === "b" ? "original model" : "fine-tuned model";

  let title: string, text: string;
  if (stop.kind === "overview") {
    title = `${TOWN[stop.town]}: all ${stop.tiles} assessed areas`;
    text = `${stop.buildings.toLocaleString("en")} buildings were assessed here; experts marked ${stop.damaged.toLocaleString("en")} damaged, ${stop.destroyed.toLocaleString("en")} of them destroyed. Only damaged buildings and false alarms are drawn.`;
  } else {
    title = `${TOWN[stop.town]}, area ${areaNo}`;
    const diff = stop.found_best - stop.found_base;
    text = `One of the hardest-hit areas, about 320 m across. Experts recorded ${stop.damaged} damaged buildings, ${stop.destroyed} of them destroyed. ` +
      (diff > 0
        ? `Fine-tuning lifts the count found from ${stop.found_base} to ${stop.found_best}.`
        : diff < 0
          ? `Here fine-tuning did not help: the original model found ${stop.found_base}, the fine-tuned one ${stop.found_best}.`
          : `Both models find ${stop.found_best}.`);
  }

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_340px]">
      <div className="relative min-w-0">
        <div ref={box} className="h-[60vh] min-h-[360px] w-full border border-rule bg-wash md:h-[620px]" />
        <div className="pointer-events-none absolute left-3 top-3 bg-ink/85 px-2 py-1 text-[11px] font-semibold uppercase tracking-wider text-paper">
          Stop {i + 1} of {stops.length}
        </div>
      </div>

      <aside className="flex flex-col gap-5">
        <div className="flex items-center gap-2">
          <button onClick={() => setI((k) => Math.max(k - 1, 0))} disabled={i === 0}
            className="flex-1 border border-ink px-3 py-2.5 text-sm font-semibold hover:bg-wash disabled:border-rule disabled:text-ink-3">
            ← Previous
          </button>
          <button onClick={() => setI((k) => Math.min(k + 1, stops.length - 1))} disabled={i === stops.length - 1}
            className="flex-1 border border-signal bg-signal px-3 py-2.5 text-sm font-semibold text-paper hover:bg-signal-dark disabled:border-rule disabled:bg-paper disabled:text-ink-3">
            Next →
          </button>
        </div>
        <div className="flex gap-1" aria-hidden>
          {stops.map((s, k) => (
            <button key={k} onClick={() => setI(k)} tabIndex={-1}
              className={`h-1.5 flex-1 ${k === i ? "bg-signal" : k < i ? "bg-ink-3" : "bg-rule"}`} />
          ))}
        </div>

        <div>
          <h3 className="font-serif text-2xl leading-snug">{title}</h3>
          <p className="mt-2 text-[15px] leading-relaxed text-ink-2">{text}</p>
        </div>

        <div className="grid grid-cols-3 border border-rule">
          {VIEWS.map((v) => (
            <button key={v.key} onClick={() => setView(v.key)}
              className={`px-1 py-2 text-[13px] ${view === v.key ? "bg-ink font-semibold text-paper" : "text-ink-2 hover:bg-wash"}`}>
              {v.label}
            </button>
          ))}
        </div>

        {view === "t" ? (
          <>
            <div className="grid grid-cols-2 gap-4">
              <Stat label="Damaged" value={stop.damaged - stop.destroyed} />
              <Stat label="Destroyed" value={stop.destroyed} />
            </div>
            <ul className="space-y-1.5 text-[13px] text-ink-2">
              <Key fill={C.damaged} label="Damaged, per experts" />
              <Key fill={C.destroyed} label="Destroyed, per experts" />
            </ul>
          </>
        ) : (
          <>
            <div className="grid grid-cols-3 gap-3">
              <Stat label="Caught" value={found} tone="red" />
              <Stat label="Missed" value={stop.damaged - found} />
              <Stat label="False alarms" value={falseAlarms} tone="grey" />
            </div>
            <ul className="space-y-1.5 text-[13px] text-ink-2">
              <Key fill={C.found} label={`Damage the ${model} caught`} />
              <Key fill={C.missed} label={`Damage it missed`} />
              <Key fill={C.falseAlarm} outline={C.found} label="False alarm: called damaged, experts say intact" />
            </ul>
          </>
        )}
        <p className="text-xs text-ink-3">Click a building for all three verdicts.</p>
      </aside>
    </div>
  );
}
