import type { RunStats } from "@/lib/data";

const ROWS = ["intact", "damaged", "destroyed"] as const;
const COLS = ["No building", "Intact", "Damaged", "Destroyed"];

// one-hue red ramp: white (0%) to deep red (100%)
function shade(v: number) {
  const a = Math.min(1, v);
  const r = Math.round(255 + (165 - 255) * a);
  const g = Math.round(255 + (15 - 255) * a);
  const b = Math.round(255 + (21 - 255) * a);
  return `rgb(${r},${g},${b})`;
}

export default function Confusion({ title, stats }: { title: string; stats: RunStats }) {
  return (
    <figure>
      <figcaption className="mb-3 text-sm font-semibold">{title}</figcaption>
      <table className="num w-full table-fixed border-collapse text-[13px]">
        <thead>
          <tr>
            <th className="w-[96px] pb-2 text-left text-xs font-normal text-ink-3">Experts said ↓</th>
            {COLS.map((c) => (
              <th key={c} className="pb-2 text-center text-xs font-normal text-ink-3">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {ROWS.map((r) => {
            const row = stats.confusion[r];
            const n = row.reduce((a, b) => a + b, 0);
            return (
              <tr key={r}>
                <th className="py-0.5 pr-2 text-left font-normal capitalize text-ink-2">{r}</th>
                {row.map((c, j) => {
                  const v = c / n;
                  return (
                    <td
                      key={j}
                      className="border-2 border-paper py-2.5 text-center"
                      style={{ background: shade(v), color: v > 0.5 ? "#ffffff" : "#161616" }}
                      title={`${c.toLocaleString("en")} of ${n.toLocaleString("en")} buildings`}
                    >
                      {(v * 100).toFixed(0)}%
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
      <div className="mt-1 text-right text-xs text-ink-3">Model said →</div>
    </figure>
  );
}
