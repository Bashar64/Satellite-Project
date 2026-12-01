import { existsSync, readFileSync } from "node:fs";
import path from "node:path";

// Built by: python src/export_dashboard.py (configs/dashboard.yaml)

export type RunKey = "base" | "run1" | "run2" | "run3";

export interface RunStats {
  f1: number;
  f1_low: number;
  f1_high: number;
  precision: number;
  recall: number;
  accuracy: number;
  catch_damaged: number;
  catch_destroyed: number;
  destroyed_as_destroyed: number;
  false_alarm: number;
  detected: number;
  loc_f1: number;
  confusion: Record<"intact" | "damaged" | "destroyed", number[]>; // columns: missed, intact, damaged, destroyed
}

export interface Town {
  label: string;
  note: string;
  buildings: number;
  tiles: number;
  counts: Record<"intact" | "damaged" | "destroyed", number>;
  always_intact_accuracy: number;
  runs: Partial<Record<RunKey, RunStats>>;
}

export interface Metrics {
  runs: Record<RunKey, string>;
  best: RunKey;
  towns: Record<string, Town>;
  gains: { town: string; from: RunKey; to: RunKey; gain: number; low: number; high: number }[];
  xbd: { f1: number; f1_low: number; f1_high: number; buildings: number; precision: number; recall: number };
  training: Record<string, { it: number; loss: number }[]>;
  map_towns: Record<string, [number, number]>;
}

export interface ExampleBuilding {
  t: number;
  b: number;
  f: number;
  pts: [number, number][];
}

export interface Example {
  stem: string;
  town: string;
  size: number;
  date: string;
  off_nadir: number;
  damaged: number;
  found_base: number;
  found_best: number;
  buildings: ExampleBuilding[];
}

const dir = path.join(process.cwd(), "public", "data");

export function loadMetrics(): Metrics {
  return JSON.parse(readFileSync(path.join(dir, "metrics.json"), "utf-8"));
}

// The before/after photos are not in git (imagery), so a deploy built from GitHub has none:
// keep only examples whose photos exist, and the page hides the section when there are none.
export function loadExamples(): Example[] {
  const file = path.join(dir, "examples.json");
  if (!existsSync(file)) return [];
  const all: Example[] = JSON.parse(readFileSync(file, "utf-8"));
  return all.filter((e) => ["pre", "post"].every((k) => existsSync(path.join(dir, "examples", `${e.stem}_${k}.jpg`))));
}

export const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
export const f2 = (v: number) => v.toFixed(2);

export interface TourStop {
  kind: "overview" | "area";
  town: string;
  stem?: string;
  tiles?: number;
  bounds: [number, number, number, number];
  buildings: number;
  damaged: number;
  destroyed: number;
  found_base: number;
  found_best: number;
  false_base: number;
  false_best: number;
}

export function loadTour(): TourStop[] {
  return JSON.parse(readFileSync(path.join(dir, "tour.json"), "utf-8"));
}
