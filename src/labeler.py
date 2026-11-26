"""A small labeling tool for Jupyter / VS Code: shows one building at a time (before | after) and records a
damage class per click. Answers are appended to the labels CSV, so you can stop any time and continue later.

    from labeler import Labeler
    Labeler.from_config("configs/syria_labeling.yaml", labeler="bashar").show()
"""
from __future__ import annotations

import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from shapely import wkt

from syria import TownImagery

LABELS = ["no-damage", "minor-damage", "major-damage", "destroyed", "unsure", "not-a-building"]
BUTTON_STYLE = {"no-damage": "success", "minor-damage": "warning", "major-damage": "danger", "destroyed": "danger",
                "unsure": "", "not-a-building": ""}
FIELDS = ["item_id", "building_id", "label", "labeler", "time_utc", "seconds"]


def load_labels(path: Path) -> pd.DataFrame:
    """All answers; the last answer per building is the one that counts."""
    if not Path(path).exists():
        return pd.DataFrame(columns=FIELDS)
    return pd.read_csv(path)


def latest_labels(path: Path) -> pd.Series:
    """Last answer per queue item (a repeat "<id>#repeat" is its own item)."""
    df = load_labels(path)
    return df.drop_duplicates("item_id", keep="last").set_index("item_id").label if len(df) else pd.Series(dtype=str)


class Labeler:
    def __init__(self, queue: pd.DataFrame, labels_path: Path, imagery: dict[str, TownImagery], labeler: str,
                 close_m: float = 25, wide_m: float = 60, pilot: int = 0):
        self.q = queue.sort_values("order").reset_index(drop=True)
        self.labels_path = Path(labels_path)
        self.imagery = imagery
        self.labeler = labeler
        self.close_m, self.wide_m = close_m, wide_m
        self.outline = True
        self.done = latest_labels(self.labels_path).to_dict()
        self.pilot = pilot                    # pause once this many items are answered (0 = never)
        self.pilot_ok = len(self.done) > pilot
        self.i = self._next_unlabeled(0)
        self.t0 = time.time()

    @classmethod
    def from_config(cls, config, labeler: str, root: Path | None = None, **kw) -> "Labeler":
        root = Path(root) if root else Path(config).resolve().parents[1]
        cfg = yaml.safe_load(open(config, encoding="utf-8"))
        data = root / cfg["data_dir"]
        queue = pd.read_csv(root / cfg["queue"])
        imagery = {t: TownImagery(data, t, c["pre"], c["post"]) for t, c in cfg["towns"].items()}
        return cls(queue, root / cfg["labels"], imagery, labeler, pilot=cfg.get("pilot", 0), **kw)

    # ---------- images ----------
    def _decorate(self, img: np.ndarray, row, half_m: float, size: int, banner: str | None, color) -> np.ndarray:
        """Resize, draw footprint outline + crosshair, and a coloured BEFORE/AFTER banner."""
        img = cv2.resize(np.ascontiguousarray(img), (size, size), interpolation=cv2.INTER_LANCZOS4)
        s = size / (2 * half_m)
        to_px = lambda x, y: (int(round((x - (row.cx - half_m)) * s)), int(round(((row.cy + half_m) - y) * s)))
        if row.show_outline and isinstance(row.wkt_utm, str) and self.outline:
            g = wkt.loads(row.wkt_utm)
            for poly in getattr(g, "geoms", [g]):
                cv2.polylines(img, [np.array([to_px(x, y) for x, y in poly.exterior.coords], np.int32)], True,
                              (0, 255, 255), 1, cv2.LINE_AA)
        c, r = size // 2, max(6, size // 45)                       # crosshair gap leaves the centre visible
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cv2.line(img, (c + dx * r, c + dy * r), (c + dx * 3 * r, c + dy * 3 * r), (255, 40, 40), 2, cv2.LINE_AA)
        if banner:
            h = max(22, size // 14)
            cv2.rectangle(img, (0, 0), (size, h), color, -1)
            cv2.putText(img, banner, (8, int(h * 0.75)), cv2.FONT_HERSHEY_SIMPLEX, h / 34, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    def render(self, i: int) -> dict:
        """PNG bytes: 'pre' and 'post' (big, for the blink view) and 'wide' (context, side by side)."""
        row = self.q.iloc[i]
        im = self.imagery[row.town]
        close = im.aligned_pair(row.cx, row.cy, self.close_m)
        wide = im.aligned_pair(row.cx, row.cy, self.wide_m)
        BLUE, ORANGE = (42, 120, 214), (235, 104, 52)
        enc = lambda a: cv2.imencode(".png", cv2.cvtColor(a, cv2.COLOR_RGB2BGR))[1].tobytes()
        big = {ph: self._decorate(close[ph], row, self.close_m, 520,
                                  f"{'BEFORE' if ph == 'pre' else 'AFTER'}  {close[ph + '_date']}", BLUE if ph == "pre" else ORANGE)
               for ph in ("pre", "post")}
        ctx = np.hstack([self._decorate(wide["pre"], row, self.wide_m, 340, f"BEFORE {wide['pre_date']}", BLUE),
                         np.full((340, 8, 3), 255, np.uint8),
                         self._decorate(wide["post"], row, self.wide_m, 340, f"AFTER {wide['post_date']}", ORANGE)])
        return {"pre": enc(big["pre"]), "post": enc(big["post"]), "wide": enc(ctx), "shift_m": close["shift_m"]}

    # ---------- bookkeeping ----------
    def _next_unlabeled(self, start: int) -> int:
        for j in range(start, len(self.q)):
            if self.q.item_id[j] not in self.done:
                return j
        return len(self.q)

    def save(self, label: str) -> None:
        item, bid = self.q.item_id[self.i], self.q.building_id[self.i]
        new = not self.labels_path.exists()
        self.labels_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.labels_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, FIELDS)
            if new:
                w.writeheader()
            w.writerow({"item_id": item, "building_id": bid, "label": label, "labeler": self.labeler,
                        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "seconds": round(time.time() - self.t0, 1)})
        self.done[item] = label

    # ---------- widget ----------
    def show(self):
        import ipywidgets as W
        from IPython.display import display

        self.w_status = W.HTML()
        self.w_big = W.Image(format="png", layout=W.Layout(width="520px"))
        self.w_wide = W.Image(format="png")
        self.w_which = W.ToggleButtons(options=["BEFORE", "AFTER"], value="AFTER",
                                       style={"button_width": "110px"})
        self.w_which.observe(lambda _: self._show_phase(), "value")
        self.w_blink = W.Play(value=0, min=0, max=1, step=1, interval=900, show_repeat=False,
                              repeat=True, description="blink")
        self.w_blink.observe(lambda ch: setattr(self.w_which, "value", "BEFORE" if ch["new"] == 0 else "AFTER"), "value")
        self.w_outline = W.Checkbox(value=True, description="outline", indent=False, layout=W.Layout(width="90px"))
        self.w_outline.observe(lambda ch: (setattr(self, "outline", ch["new"]), self._go(self.i)), "value")
        buttons = [W.Button(description=l, button_style=BUTTON_STYLE[l], layout=W.Layout(width="130px")) for l in LABELS]
        for b in buttons:
            b.on_click(lambda b: self._answer(b.description))
        back = W.Button(description="◀ back", layout=W.Layout(width="90px"))
        skip = W.Button(description="skip ▶", layout=W.Layout(width="90px"))
        back.on_click(lambda _: self._go(max(0, self.i - 1)))
        skip.on_click(lambda _: self._go(min(len(self.q), self.i + 1)))
        help_ = W.HTML("<small>Big image: 50 m across, flip BEFORE/AFTER or press ▶ to blink. "
                       "The AFTER image is shifted and colour-matched onto BEFORE, so look for changes in <b>shape</b>. "
                       "Bottom: 120 m context. Label the building under the red crosshair.</small>")
        self.w_pilot = W.Button(description="pilot reviewed: continue", button_style="info",
                                layout=W.Layout(width="220px", display="none"))
        self.w_pilot.on_click(lambda _: self._end_pilot())
        self.w_buttons = W.HBox(buttons)
        display(W.VBox([self.w_status, help_, W.HBox([self.w_which, self.w_blink, self.w_outline]), self.w_big,
                        self.w_buttons, W.HBox([back, skip, self.w_pilot]), self.w_wide]))
        self._go(self.i)

    def _cached_render(self, i: int) -> dict:
        """Render item i (or take it from the prefetch) and start preparing the next unlabeled item."""
        from concurrent.futures import ThreadPoolExecutor
        if not hasattr(self, "_pool"):
            self._pool, self._cache = ThreadPoolExecutor(1), {}
        key = (i, self.outline)
        fut = self._cache.pop(key, None)
        imgs = fut.result() if fut else self.render(i)
        nxt = self._next_unlabeled(i + 1)
        if nxt < len(self.q) and (nxt, self.outline) not in self._cache:
            self._cache = {(nxt, self.outline): self._pool.submit(self.render, nxt)}
        return imgs

    def _show_phase(self):
        if getattr(self, "_imgs", None):
            self.w_big.value = self._imgs["pre" if self.w_which.value == "BEFORE" else "post"]

    def _answer(self, label: str):
        if self.i >= len(self.q):
            return
        self.save(label)
        self._go(self._next_unlabeled(self.i + 1))

    def _end_pilot(self):
        self.pilot_ok = True
        self.w_pilot.layout.display = "none"
        self.w_buttons.layout.display = None
        self._go(self.i)

    def _go(self, i: int):
        self.i = i
        n_done = sum(b in self.done for b in self.q.item_id)
        if self.pilot and not self.pilot_ok and n_done >= self.pilot:
            self.w_status.value = (f"<b>Pilot done: {n_done} answers.</b> Stop here and review them with Claude "
                                   "(section 'Pilot review' below). Press the blue button when the review is done.")
            self.w_buttons.layout.display = "none"
            self.w_pilot.layout.display = None
            return
        if i >= len(self.q):
            self.w_status.value = f"<b>All {len(self.q)} buildings labeled.</b> Use ◀ back to review."
            return
        row = self.q.iloc[i]
        prev = self.done.get(row.item_id)
        stage = (f"<b>Pilot: {min(n_done, self.pilot)} / {self.pilot}</b> &nbsp;·&nbsp; " if self.pilot and not self.pilot_ok else "")
        self.w_status.value = (stage + f"{n_done} / {len(self.q)} labeled in total &nbsp;·&nbsp; item {i + 1} &nbsp;·&nbsp; {row.town}"
                               + (f" &nbsp;·&nbsp; your earlier answer: <b>{prev}</b>" if prev else ""))
        try:
            self._imgs = self._cached_render(i)
            self.w_wide.value = self._imgs["wide"]
            self._show_phase()
        except ValueError as e:
            self.w_status.value += f" &nbsp;·&nbsp; <span style='color:#a1201a'>image problem: {e} (press unsure)</span>"
        self.t0 = time.time()


# ---------- quality checks ----------
def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    """Agreement between two sets of answers, corrected for agreement by chance (1 = perfect, 0 = chance)."""
    cats = sorted(set(a) | set(b))
    t = pd.crosstab(a, b).reindex(index=cats, columns=cats, fill_value=0).to_numpy(float)
    n = t.sum()
    po = np.trace(t) / n
    pe = (t.sum(0) * t.sum(1)).sum() / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def consistency(labels_path: Path) -> dict:
    """Compare first answers with the answers to the repeated items."""
    lab = latest_labels(labels_path)
    if lab.empty:
        return {"pairs": 0}
    rep = lab[lab.index.str.endswith("#repeat")]
    pairs = pd.DataFrame({"first": lab.reindex(rep.index.str.replace("#repeat", "", regex=False)).values,
                          "repeat": rep.values}, index=rep.index.str.replace("#repeat", "", regex=False)).dropna()
    if pairs.empty:
        return {"pairs": 0}
    dmg = lambda s: s.isin(["minor-damage", "major-damage", "destroyed"])
    return {"pairs": len(pairs), "same_answer": float((pairs["first"] == pairs["repeat"]).mean()),
            "kappa_4class": cohen_kappa(pairs["first"], pairs["repeat"]),
            "same_damaged_vs_not": float((dmg(pairs["first"]) == dmg(pairs["repeat"])).mean()),
            "kappa_damaged_vs_not": cohen_kappa(dmg(pairs["first"]), dmg(pairs["repeat"])),
            "table": pd.crosstab(pairs["first"], pairs["repeat"])}


def review(tool: "Labeler", label: str, n: int = 8, seed: int = 0):
    """Show up to n of your answers with this label (close-up before | after), to check them by eye."""
    import matplotlib.pyplot as plt

    lab = latest_labels(tool.labels_path)
    items = lab[lab == label].index
    if len(items) == 0:
        print(f"no answers '{label}' yet")
        return
    items = pd.Series(items).sample(min(n, len(items)), random_state=seed)
    rows = tool.q.set_index("item_id").loc[items]
    fig, axs = plt.subplots(len(rows), 2, figsize=(7, 3.4 * len(rows)), squeeze=False)
    for (item, r), (a, b) in zip(rows.iterrows(), axs):
        r = r.copy()
        r["item_id"] = item
        for ax, phase in ((a, "pre"), (b, "post")):
            v = tool.imagery[r.town].aligned_pair(r.cx, r.cy, tool.close_m)
            ax.imshow(tool._decorate(v[phase], r, tool.close_m, 300, None, None))
            ax.axis("off")
        a.set_title(f"{item}  ·  before", fontsize=8, loc="left")
        b.set_title("after", fontsize=8, loc="left")
    fig.suptitle(f"your '{label}' answers", x=0.01, ha="left", fontweight="bold")
    plt.tight_layout()
    plt.show()


def weighted_damage_share(tool: "Labeler") -> pd.DataFrame:
    """Estimated share of each class per town, using the sampling weights (repeats and 'unsure' left out)."""
    lab = latest_labels(tool.labels_path)
    q = tool.q.set_index("item_id").join(lab.rename("label"), how="inner")
    q = q[(q.weight > 0) & ~q.label.isin(["unsure", "not-a-building"])]
    if q.empty:
        return pd.DataFrame()
    t = q.groupby(["town", "label"]).weight.sum().unstack(fill_value=0)
    return t.div(t.sum(1), axis=0)
