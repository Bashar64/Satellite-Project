"use client";

import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ErrorBar,
  LabelList,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const INK_2 = "#555555";
const INK_3 = "#7a7a7a";
const RULE = "#e3e3e3";
const SIGNAL = "#c8102e";
const BASELINE = "#8a8a8a";
const REFERENCE = "#3d3d3d";

const axis = { stroke: RULE, tick: { fill: INK_2, fontSize: 12 }, tickLine: false };

interface Row {
  name: string;
  short?: string;
  value: number;
  low: number;
  high: number;
  color: string;
  note?: string;
}

function TipBox({ active, payload }: { active?: boolean; payload?: { payload: Row }[] }) {
  if (!active || !payload?.length) return null;
  const r = payload[0].payload;
  return (
    <div className="border border-rule bg-paper px-3 py-2 text-[13px] shadow-[0_1px_0_#e3e3e3]">
      <div className="font-semibold">{r.name}</div>
      <div className="num">
        F1 {r.value.toFixed(2)} <span className="text-ink-3">(95% range {r.low.toFixed(2)}–{r.high.toFixed(2)})</span>
      </div>
      {r.note && <div className="mt-1 text-ink-3">{r.note}</div>}
    </div>
  );
}

function useNarrow(px = 640) {
  const [narrow, setNarrow] = useState(false);
  useEffect(() => {
    const q = window.matchMedia(`(max-width: ${px}px)`);
    const on = () => setNarrow(q.matches);
    on();
    q.addEventListener("change", on);
    return () => q.removeEventListener("change", on);
  }, [px]);
  return narrow;
}

/** Horizontal F1 bars with 95% ranges. On phones the category labels use the short names. */
export function F1Bars({ rows, height = 220, reference }: { rows: Row[]; height?: number; reference?: number }) {
  const narrow = useNarrow();
  const data = rows.map((r) => ({ ...r, name: narrow && r.short ? r.short : r.name, err: [r.value - r.low, r.high - r.value] }));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} layout="vertical" margin={{ top: 8, right: narrow ? 40 : 56, bottom: 8, left: 0 }} barCategoryGap={14}>
        <CartesianGrid horizontal={false} stroke={RULE} />
        <XAxis type="number" domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} {...axis} />
        <YAxis type="category" dataKey="name" width={narrow ? 96 : 190} {...axis} axisLine={false} />
        {reference !== undefined && (
          <ReferenceLine x={reference} stroke={REFERENCE} strokeWidth={1}
            label={{ value: "xBD level", position: "top", fill: INK_3, fontSize: 11 }} />
        )}
        <Tooltip content={<TipBox />} cursor={{ fill: "#f6f5f3" }} />
        <Bar dataKey="value" radius={[0, 2, 2, 0]} isAnimationActive={false}>
          {data.map((d) => (
            <Cell key={d.name} fill={d.color} />
          ))}
          <ErrorBar dataKey="err" direction="x" stroke={INK_2} strokeWidth={1} width={6} />
          <LabelList
            dataKey="value"
            content={(p) => {
              // place the value just past the whisker, not on top of it
              const { x, y, width, height, index } = p as { x: number; y: number; width: number; height: number; index: number };
              const d = data[index];
              const xHigh = x + (width / d.value) * d.high;
              return (
                <text x={xHigh + 10} y={y + height / 2} dominantBaseline="central" fill="#161616" fontSize={13} fontWeight={600}>
                  {d.value.toFixed(2)}
                </text>
              );
            }}
          />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

interface CatchRow {
  name: string;
  base: number;
  best: number;
}

function CatchTip({ active, payload, label }: { active?: boolean; payload?: { dataKey: string; value: number }[]; label?: string }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="border border-rule bg-paper px-3 py-2 text-[13px]">
      <div className="font-semibold">{label}</div>
      {payload.map((p) => (
        <div key={p.dataKey} className="num flex items-center gap-2">
          <span className="h-2.5 w-2.5" style={{ background: p.dataKey === "best" ? SIGNAL : BASELINE }} />
          {p.dataKey === "best" ? "Fine-tuned" : "Original"}: {(p.value * 100).toFixed(1)}%
        </div>
      ))}
    </div>
  );
}

/** Share of buildings flagged as damaged, per expert class: original vs fine-tuned. */
export function CatchBars({ rows }: { rows: CatchRow[] }) {
  return (
    <div>
      <div className="mb-2 flex gap-5 text-[13px] text-ink-2">
        <span className="flex items-center gap-2"><span className="h-3 w-3" style={{ background: BASELINE }} />Original model</span>
        <span className="flex items-center gap-2"><span className="h-3 w-3" style={{ background: SIGNAL }} />Fine-tuned model</span>
      </div>
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={rows} margin={{ top: 24, right: 8, bottom: 4, left: -12 }} barGap={2} barCategoryGap="28%">
          <CartesianGrid vertical={false} stroke={RULE} />
          <XAxis dataKey="name" {...axis} />
          <YAxis domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tickFormatter={(v) => `${v * 100}%`} {...axis} axisLine={false} />
          <Tooltip content={<CatchTip />} cursor={{ fill: "#f6f5f3" }} />
          <Bar dataKey="base" fill={BASELINE} radius={[2, 2, 0, 0]} isAnimationActive={false}>
            <LabelList dataKey="base" position="top" formatter={(v: number) => `${Math.round(v * 100)}%`}
              style={{ fill: INK_2, fontSize: 12 }} />
          </Bar>
          <Bar dataKey="best" fill={SIGNAL} radius={[2, 2, 0, 0]} isAnimationActive={false}>
            <LabelList dataKey="best" position="top" formatter={(v: number) => `${Math.round(v * 100)}%`}
              style={{ fill: "#161616", fontSize: 12, fontWeight: 600 }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
