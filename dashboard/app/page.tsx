import BeforeAfter from "@/components/BeforeAfter";
import { CatchBars, F1Bars } from "@/components/Charts";
import Confusion from "@/components/Confusion";
import MapSection from "@/components/MapSection";
import { f2, loadExamples, loadMetrics, loadTour, pct, type RunKey } from "@/lib/data";

const SIGNAL = "#c8102e";
const BASELINE = "#8a8a8a";
const REFERENCE = "#3d3d3d";

const RUN_NOTES: Record<RunKey, string> = {
  base: "ChangeOS trained on xBD: 19 disasters worldwide, no Turkish data.",
  run1: "Fine-tuned on four Turkish towns (Adıyaman, Kahramanmaraş, Osmaniye, Gaziantep).",
  run2: "Same towns; training views centred on partly damaged buildings, damage classes weighted up.",
  run3: "Fine-tune 2 plus Malatya, whose after photos are snow-covered: more damaged examples.",
};

const SHORT: Record<RunKey, string> = { base: "Original", run1: "Fine-tune 1", run2: "Fine-tune 2", run3: "Fine-tune 3" };

// "+0.06", "−0.01"; a value that rounds to zero is shown as 0.00 with no sign
function signed(v: number) {
  const s = v.toFixed(2);
  if (Number(s) === 0) return "0.00";
  return v > 0 ? `+${s}` : `−${s.slice(1)}`;
}

const NAV = [["gap", "Findings"], ["map", "Map"], ["examples", "Before / after"], ["improved", "Damage types"],
  ["models", "Models"], ["method", "Method"]];

function Section({ id, kicker, title, children, intro }: {
  id: string; kicker: string; title: string; intro?: React.ReactNode; children: React.ReactNode;
}) {
  return (
    <section id={id} className="border-t border-rule py-12 md:py-20">
      <div className="wrap">
        <div className="mb-8 max-w-[820px] md:mb-10">
          <div className="text-xs font-semibold uppercase tracking-[0.14em] text-signal">{kicker}</div>
          <h2 className="mt-3 font-serif text-[28px] leading-tight md:text-[40px]">{title}</h2>
          {intro && <div className="mt-4 text-base leading-relaxed text-ink-2 md:text-[17px]">{intro}</div>}
        </div>
        {children}
      </div>
    </section>
  );
}

function Figure({ label, before, after, unit = "", note }: {
  label: string; before: string; after: string; unit?: string; note: string;
}) {
  return (
    <div className="border-t-2 border-ink pt-4">
      <div className="text-[13px] font-semibold text-ink-2">{label}</div>
      <div className="mt-3 flex items-baseline gap-3">
        <span className="num font-serif text-2xl text-baseline line-through decoration-1">{before}{unit}</span>
        <span className="num font-serif text-[40px] leading-none text-signal md:text-5xl">{after}{unit}</span>
      </div>
      <p className="mt-3 text-[13px] leading-snug text-ink-3">{note}</p>
    </div>
  );
}

export default function Page() {
  const m = loadMetrics();
  const examples = loadExamples();
  const tour = loadTour();
  const nav = examples.length ? NAV : NAV.filter(([id]) => id !== "examples");
  const best = m.best;
  const ant = m.towns.antakya;
  const isl = m.towns.islahiye;
  const mal = m.towns.malatya;
  const A0 = ant.runs.base!;
  const A1 = ant.runs[best]!;
  const gain = m.gains.find((g) => g.town === "antakya" && g.from === "base" && g.to === best)!;
  const runKeys = Object.keys(m.runs) as RunKey[];
  const malBest = (["run2", "run1"] as RunKey[]).find((k) => mal.runs[k])!;

  return (
    <main>
      <header className="sticky top-0 z-20 border-b border-rule bg-paper/95 backdrop-blur-sm">
        <div className="h-1 bg-signal" />
        <div className="wrap flex items-center justify-between py-3">
          <a href="#top" className="font-serif text-base font-semibold tracking-tight md:text-lg">
            Satellite Damage Assessment
          </a>
          <nav className="hidden gap-6 text-sm text-ink-2 md:flex">
            {nav.map(([id, l]) => (
              <a key={id} href={`#${id}`} className="hover:text-signal">{l}</a>
            ))}
          </nav>
        </div>
        {/* phones: the section links scroll sideways under the title */}
        <nav className="no-scrollbar wrap flex gap-5 overflow-x-auto whitespace-nowrap pb-2.5 text-[13px] text-ink-2 md:hidden">
          {nav.map(([id, l]) => (
            <a key={id} href={`#${id}`} className="hover:text-signal">{l}</a>
          ))}
        </nav>
      </header>

      {/* hero */}
      <section id="top" className="wrap pb-14 pt-10 md:pb-20 md:pt-20">
        <div className="text-xs font-semibold uppercase tracking-[0.14em] text-signal">
          Kahramanmaraş earthquakes · 6 February 2023 · Antakya, Hatay
        </div>
        <h1 className="mt-5 max-w-[1000px] font-serif text-[34px] leading-[1.08] tracking-tight sm:text-[44px] md:text-[64px]">
          A global damage model missed most of Antakya. Local training more than doubled what it finds.
        </h1>
        <p className="mt-6 max-w-[680px] text-lg leading-relaxed text-ink-2">
          We tested a widely used satellite building-damage model on {ant.buildings.toLocaleString("en")} buildings
          in Antakya, the city hit hardest by the earthquake, against expert assessments. Off the shelf
          it recognised only {pct(A0.recall)} of damaged buildings. Fine-tuned on other affected Turkish towns, never on
          Antakya itself, it finds {pct(A1.recall)} and is right {pct(A1.precision)} of the time it raises a flag.
        </p>

        <div className="mt-12 grid gap-8 sm:grid-cols-2 lg:grid-cols-4">
          <Figure label="Damage score (F1)" before={f2(A0.f1)} after={f2(A1.f1)}
            note={`+${f2(gain.gain)} on the same buildings; 95% range +${f2(gain.low)} to +${f2(gain.high)}.`} />
          <Figure label="Damaged buildings found" before={pct(A0.recall).slice(0, -1)} after={pct(A1.recall).slice(0, -1)} unit="%"
            note={`Of ${(ant.counts.damaged + ant.counts.destroyed).toLocaleString("en")} buildings the experts marked damaged or destroyed.`} />
          <Figure label="Destroyed buildings called destroyed" before={pct(A0.destroyed_as_destroyed).slice(0, -1)}
            after={pct(A1.destroyed_as_destroyed).slice(0, -1)} unit="%"
            note={`Of ${ant.counts.destroyed.toLocaleString("en")} buildings the experts marked destroyed.`} />
          <Figure label="Flags that are correct" before={pct(A0.precision).slice(0, -1)} after={pct(A1.precision).slice(0, -1)} unit="%"
            note="When the model marks a building damaged, how often the experts agree." />
        </div>
      </section>

      <Section id="gap" kicker="Findings" title="The model works where it was trained, not in Antakya"
        intro={<>
          On the disasters it learned from, the model scores {f2(m.xbd.f1)}. On Antakya the same model drops to{" "}
          {f2(A0.f1)}: the buildings, the city fabric and the camera angles are all unlike its training data. Fine-tuning
          on nearby towns recovers part of that gap. Bars show the score; whiskers show the 95% range from resampling
          the satellite tiles.
        </>}>
        <div className="max-w-[880px]">
          <F1Bars height={210} rows={[
            { name: "Its own test set (xBD, worldwide)", short: "xBD test set", value: m.xbd.f1, low: m.xbd.f1_low, high: m.xbd.f1_high, color: REFERENCE,
              note: `${m.xbd.buildings.toLocaleString("en")} buildings from the disasters it was trained on` },
            { name: "Antakya, original model", short: "Antakya, before", value: A0.f1, low: A0.f1_low, high: A0.f1_high, color: BASELINE,
              note: "No local training" },
            { name: "Antakya, fine-tuned", short: "Antakya, after", value: A1.f1, low: A1.f1_low, high: A1.f1_high, color: SIGNAL,
              note: m.runs[best] },
          ]} />
          <p className="mt-3 text-xs text-ink-3">
            F1 per building, damaged (incl. destroyed) vs not. 1.0 would match the experts exactly.
          </p>
        </div>
      </Section>

      <Section id="map" kicker="Map" title="A guided tour of the damage"
        intro={<>
          Start with the whole of Antakya, then step through its hardest-hit areas and on to Islahiye. Only damage is drawn:
          red is damage the model caught, black is damage it missed, outlined white is a false alarm. Switch to the
          original model at any stop to see what fine-tuning changed.
        </>}>
        <MapSection stops={tour} />
      </Section>

      {examples.length > 0 && <Section id="examples" kicker="Before / after" title="What the models see"
        intro={<>
          Four Antakya areas, zoomed in on the worst-hit block. Red outlines are damage the fine-tuned model caught; white
          dashed outlines are damage it still misses. Use Blink to flip between the two photos: collapsed buildings
          jump out. The buttons on the right walk through the model’s successes and failures one building at a time.
        </>}>
        <BeforeAfter examples={examples} />
      </Section>}

      <Section id="improved" kicker="Where it improved" title="Collapse is now recognised; partial damage is still hard"
        intro={<>
          The gain comes mostly from destroyed buildings: the fine-tuned model calls {pct(A1.destroyed_as_destroyed)} of them
          destroyed, up from {pct(A0.destroyed_as_destroyed)}. Partly damaged buildings are a different story. Cracks and
          partial collapse are often invisible from above, and the model still flags only {pct(A1.catch_damaged)} of them.
        </>}>
        <div className="grid gap-12 lg:grid-cols-[1fr_1fr] lg:gap-16">
          <figure>
            <figcaption className="mb-4 text-sm font-semibold">Antakya: share of buildings flagged as damaged</figcaption>
            <CatchBars rows={[
              { name: "Partly damaged", base: A0.catch_damaged, best: A1.catch_damaged },
              { name: "Destroyed", base: A0.catch_destroyed, best: A1.catch_destroyed },
              { name: "Intact (false alarms)", base: A0.false_alarm, best: A1.false_alarm },
            ]} />
          </figure>
          <div className="grid gap-8">
            <Confusion title="Original model" stats={A0} />
            <Confusion title="Fine-tuned model" stats={A1} />
            <p className="text-[13px] leading-relaxed text-ink-3">
              Each row adds up to 100%: of the buildings the experts put in that class, the share the model put in each
              column. A perfect model would fill the diagonal. “No building” means the model did not detect a building
              there at all.
            </p>
          </div>
        </div>
      </Section>

      <Section id="models" kicker="Models" title="Three rounds of fine-tuning"
        intro={<>
          Each round was trained on a free cloud GPU and tested on towns it never saw. Islahiye has clean, nearly
          overhead photos; Malatya’s after photos are covered in snow, which defeats the original model completely.
        </>}>
        {/* phones: one card per model */}
        <div className="grid gap-3 md:hidden">
          {runKeys.map((k) => {
            const a = ant.runs[k]!;
            const i = isl.runs[k];
            const ml = mal.runs[k];
            const isBest = k === best;
            const cells: [string, string][] = [
              ["Antakya F1", `${f2(a.f1)} (${f2(a.f1_low)}–${f2(a.f1_high)})`],
              ["Found", pct(a.recall)],
              ["Flags correct", pct(a.precision)],
              ["False alarms", pct(a.false_alarm, 1)],
              ["Islahiye F1", i ? f2(i.f1) : "–"],
              ["Malatya F1", ml ? f2(ml.f1) : "trained on"],
            ];
            return (
              <div key={k} className={`border-t-2 p-4 ${isBest ? "border-signal bg-[#fdf3f4]" : "border-ink bg-wash"}`}>
                <div className={`font-semibold ${isBest ? "text-signal" : ""}`}>{m.runs[k]}</div>
                <div className="mt-0.5 text-[13px] leading-snug text-ink-3">{RUN_NOTES[k]}</div>
                <dl className="num mt-3 grid grid-cols-2 gap-x-4 gap-y-2 text-[14px]">
                  {cells.map(([label, v]) => (
                    <div key={label}>
                      <dt className="text-xs text-ink-3">{label}</dt>
                      <dd className="font-semibold">{v}</dd>
                    </div>
                  ))}
                </dl>
              </div>
            );
          })}
        </div>
        <div className="hidden md:block">
          <table className="num w-full border-collapse text-[14px]">
            <thead>
              <tr className="border-b-2 border-ink text-left text-xs uppercase tracking-wider text-ink-3">
                <th className="py-3 pr-4 font-semibold">Model</th>
                <th className="px-3 py-3 text-right font-semibold">Antakya F1</th>
                <th className="px-3 py-3 text-right font-semibold">Found</th>
                <th className="px-3 py-3 text-right font-semibold">Flags correct</th>
                <th className="px-3 py-3 text-right font-semibold">False alarms</th>
                <th className="px-3 py-3 text-right font-semibold">Islahiye F1</th>
                <th className="py-3 pl-3 text-right font-semibold">Malatya F1</th>
              </tr>
            </thead>
            <tbody>
              {runKeys.map((k) => {
                const a = ant.runs[k]!;
                const i = isl.runs[k];
                const ml = mal.runs[k];
                const isBest = k === best;
                return (
                  <tr key={k} className={`border-b border-rule align-top ${isBest ? "bg-[#fdf3f4]" : ""}`}>
                    <td className="py-3.5 pr-4">
                      <div className={`font-semibold ${isBest ? "text-signal" : ""}`}>{m.runs[k]}</div>
                      <div className="mt-0.5 max-w-[460px] text-[13px] leading-snug text-ink-3">{RUN_NOTES[k]}</div>
                    </td>
                    <td className="px-3 py-3.5 text-right">
                      <span className="font-semibold">{f2(a.f1)}</span>
                      <div className="text-xs text-ink-3">{f2(a.f1_low)}–{f2(a.f1_high)}</div>
                    </td>
                    <td className="px-3 py-3.5 text-right">{pct(a.recall)}</td>
                    <td className="px-3 py-3.5 text-right">{pct(a.precision)}</td>
                    <td className="px-3 py-3.5 text-right">{pct(a.false_alarm, 1)}</td>
                    <td className="px-3 py-3.5 text-right">{i ? f2(i.f1) : "–"}</td>
                    <td className="py-3.5 pl-3 text-right">
                      {ml ? f2(ml.f1) : <span className="text-xs text-ink-3">trained on</span>}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="mt-10 grid gap-8 md:grid-cols-3">
          {m.gains
            .filter((g) => g.town === "antakya" && ((g.from === "base" && g.to === "run1") || (g.from === "run1" && g.to === "run2") || (g.from === "run2" && g.to === "run3")))
            .map((g) => {
              const sure = g.low > 0;
              return (
                <div key={g.to} className="border-l-2 border-signal pl-4">
                  <div className="text-xs uppercase tracking-wider text-ink-3">{SHORT[g.from]} → {SHORT[g.to]}</div>
                  <div className="num mt-1 font-serif text-3xl">{signed(g.gain)}</div>
                  <div className="text-[13px] text-ink-2">
                    Antakya F1, 95% range {signed(g.low)} to {signed(g.high)}.{" "}
                    {sure ? "A real improvement." : "Could be chance."}
                  </div>
                </div>
              );
            })}
        </div>
        <p className="mt-8 max-w-[760px] text-[15px] leading-relaxed text-ink-2">
          On snowy Malatya the original model scores {f2(mal.runs.base!.f1)}: it finds almost nothing. After fine-tuning on
          other towns it reaches {f2(mal.runs[malBest]!.f1)}. Fine-tune 3 then trained on Malatya, so it is not scored there.
        </p>
      </Section>

      <Section id="reading" kicker="Reading the numbers" title="Why accuracy would mislead here"
        intro={<>
          Most buildings in Antakya’s assessed areas were left standing, so accuracy flatters any model. Labelling every
          building intact, without looking at a single photo, is already {pct(ant.always_intact_accuracy, 1)} accurate.
          The fine-tuned model reaches {pct(A1.accuracy, 1)}. F1 ignores the easy intact buildings and scores only how well
          damage is found, which is why it is used throughout.
        </>}>
        <div className="grid gap-px border border-rule bg-rule sm:grid-cols-3">
          {[
            ["Always say intact", ant.always_intact_accuracy, "0.00", BASELINE],
            ["Original model", A0.accuracy, f2(A0.f1), BASELINE],
            ["Fine-tuned model", A1.accuracy, f2(A1.f1), SIGNAL],
          ].map(([name, acc, f1, color]) => (
            <div key={name as string} className="bg-paper p-6">
              <div className="text-sm font-semibold">{name as string}</div>
              <div className="mt-4 grid grid-cols-2 gap-4">
                <div>
                  <div className="text-xs text-ink-3">Accuracy</div>
                  <div className="num font-serif text-3xl text-ink-2">{pct(acc as number, 1)}</div>
                </div>
                <div>
                  <div className="text-xs text-ink-3">F1</div>
                  <div className="num font-serif text-3xl" style={{ color: color as string }}>{f1 as string}</div>
                </div>
              </div>
            </div>
          ))}
        </div>
      </Section>

      <Section id="method" kicker="Method and data" title="How this was measured">
        <div className="grid gap-x-16 gap-y-10 text-[15px] leading-relaxed text-ink-2 md:grid-cols-2">
          <div>
            <h3 className="mb-2 font-semibold text-ink">Ground truth</h3>
            <p>
              Expert building-damage maps from the BRIGHT dataset (Chen et al., 2025): intact, damaged or destroyed, for
              1,114 tiles of 1024 × 1024 pixels at about 0.3 m in seven cities. BRIGHT provides the pre-earthquake photo;
              the post-earthquake photo is the best-covering Maxar Open Data acquisition, aligned to it.
            </p>
          </div>
          <div>
            <h3 className="mb-2 font-semibold text-ink">Model</h3>
            <p>
              ChangeOS (Swin-T backbone) trained on xBD, the xView2 benchmark. Fine-tuning keeps its five xBD outputs;
              minor and major damage are merged into BRIGHT’s “damaged” class. 4,000 training steps per round on a Kaggle
              T4 GPU.
            </p>
          </div>
          <div>
            <h3 className="mb-2 font-semibold text-ink">Fair testing</h3>
            <p>
              Data is split by whole town, never by tile. Antakya and Islahiye are never trained on, and their labels were
              never uploaded to the training machine. Scores are per building; the 95% ranges come from 1,000 resamples of
              the satellite tiles, and model-to-model gains are measured on the same buildings.
            </p>
          </div>
          <div>
            <h3 className="mb-2 font-semibold text-ink">Limits</h3>
            <p>
              Before and after photos were taken from different angles: the roof of a 15 m building moves about 12 m between
              them. Partial damage remains mostly undetected, so the model suits triage, pointing analysts to the worst-hit
              blocks, rather than counting damaged homes.
            </p>
          </div>
        </div>
      </Section>

      <footer className="border-t-4 border-signal bg-ink text-[13px] text-[#bdbdbd]">
        <div className="wrap grid gap-4 py-10 md:grid-cols-2">
          <div>
            <div className="font-serif text-lg text-paper">Satellite Damage Assessment</div>
            <p className="mt-2 max-w-[440px]">
              Fine-tuning a satellite building-damage model on local data, tested on Antakya after the 2023 earthquake.
            </p>
            <a href="https://github.com/Bashar64/Satellite-Project" className="mt-3 inline-block text-paper underline underline-offset-4 hover:text-[#ff8a95]">
              Code and method on GitHub
            </a>
          </div>
          <div className="space-y-1 md:text-right">
            <p>Damage labels: BRIGHT, Chen et al. 2025, CC BY-SA 4.0.</p>
            <p>Imagery: Maxar Open Data Program, CC BY-NC 4.0.</p>
            <p>Base map: OpenFreeMap, © OpenMapTiles, © OpenStreetMap contributors.</p>
          </div>
        </div>
      </footer>
    </main>
  );
}
