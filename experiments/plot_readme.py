"""Generate the README benchmark figure from the published experiment JSON."""
import json
from math import log10
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SCALE = 2
BACKGROUND = "#f3f6fa"
INK = "#142137"
MUTED = "#516078"
BASELINE = "#7990af"
SHRF = "#1b65d3"


def result(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def font(size, bold=False):
    candidates = ("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    for name in candidates:
        try:
            return ImageFont.truetype(name, size * SCALE)
        except OSError:
            continue
    return ImageFont.load_default(size=size * SCALE)


def panel(draw, left, kicker, title, subtitle, entries, summary):
    right = left + 350

    def box(x0, y0, x1, y1, radius, fill):
        draw.rounded_rectangle(tuple(int(v*SCALE) for v in (x0,y0,x1,y1)),
                               radius=radius*SCALE, fill=fill)

    def text(x, y, value, size, bold=False, color=INK, anchor="lt"):
        draw.text((x*SCALE,y*SCALE), value, font=font(size,bold), fill=color, anchor=anchor)

    box(left, 90, right, 352, 13, "white")
    text(left+21, 111, kicker, 12, True, SHRF)
    text(left+21, 136, title, 23, True)
    text(left+21, 169, subtitle, 13, False, MUTED)
    biggest = max(value for _, value, _ in entries)
    for index, (label, value, display) in enumerate(entries):
        y = 212+48*index
        text(left+21, y, label, 14, True)
        text(right-21, y, display, 14, True, anchor="rt")
        box(left+21, y+21, right-21, y+31, 5, "#e5ebf3")
        length = 308*value/biggest
        box(left+21, y+21, left+21+length, y+31, min(5,int(length/2)), (BASELINE,SHRF)[index])
    text(left+21, 324, summary, 13, True, MUTED)


def memory_figure(memory, compact, output):
    width, height = 860, 412
    left, right, top, bottom = 108, 789, 127, 326
    rows = memory["contexts"]
    contexts = [row["tokens"] for row in rows]
    gqa = [row["gqa8"]["kv_bytes"] / 1e9 for row in rows]
    image = Image.new("RGB", (width*SCALE, height*SCALE), BACKGROUND)
    draw = ImageDraw.Draw(image)

    def text(x, y, value, size, *, bold=False, color=INK, anchor="lt"):
        draw.text((x*SCALE, y*SCALE), value, font=font(size, bold), fill=color, anchor=anchor)

    def y_coord(gigabytes):
        return bottom-(log10(gigabytes)+1)*(bottom-top)/5

    def x_coord(tokens):
        ratio = log10(tokens/contexts[0])/log10(contexts[-1]/contexts[0])
        return left+ratio*(right-left)

    text(28, 24, "Modeled resident memory by context length", 27, bold=True)
    text(28, 62, "Batch 1 · width 4,096 · 32 layers · log–log axes", 15, color=MUTED)
    text(28, 103, "GB", 13, bold=True, color=MUTED)
    text(514, 103, "●  GQA-8 FP16", 14, bold=True, color=MUTED)
    text(654, 103, "●  Compact SHRF FP32", 14, bold=True, color=SHRF)
    for value in (.1, 1, 10, 100, 1000, 10_000):
        y = y_coord(value)
        draw.line((left*SCALE, y*SCALE, right*SCALE, y*SCALE), fill="#d5e0ed", width=SCALE)
        text(left-12, y, f"{value:g}", 13, color=MUTED, anchor="rm")

    for tokens in contexts:
        x = x_coord(tokens)
        label = f"{tokens/1e6:g}M" if tokens >= 1_000_000 else f"{tokens/1000:g}k"
        text(x, bottom+13, label, 13, color=MUTED, anchor="mt")

    for values, color, label_offset, anchor in ((gqa, MUTED, -10, "mb"),
                                                ([compact]*len(rows), SHRF, 10, "mt")):
        points = [(x_coord(tokens)*SCALE, y_coord(value)*SCALE)
                  for tokens, value in zip(contexts, values, strict=True)]
        draw.line(points, fill=color, width=3*SCALE)
        for (x, y), value in zip(points, values, strict=True):
            radius = 4*SCALE
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)
            text(x/SCALE, y/SCALE+label_offset, f"{value:,.3f}", 12, bold=True, color=color, anchor=anchor)

    text(28, 378, "Storage model for fixed SHRF depth. Model weights and the SQLite archive are excluded.",
         15, color=MUTED)
    image.resize((width, height), Image.Resampling.LANCZOS).save(output, optimize=True)


def omega_figure(output: Path):
    mem_comp = result("omega_memory_comparison")["summary"]
    assoc = result("omega_associative_benchmark")["summary"]

    width, height = 1140, 420
    image = Image.new("RGB", (width * SCALE, height * SCALE), BACKGROUND)
    draw = ImageDraw.Draw(image)

    def box(x0, y0, x1, y1, radius, fill, outline=None):
        draw.rounded_rectangle(
            tuple(int(v * SCALE) for v in (x0, y0, x1, y1)),
            radius=radius * SCALE, fill=fill, outline=outline, width=SCALE if outline else 0,
        )

    def text(x, y, value, size, *, bold=False, color=INK, anchor="lt"):
        draw.text((x * SCALE, y * SCALE), value, font=font(size, bold), fill=color, anchor=anchor)

    text(24, 20, "SHRF-Omega vs Local-Only & GQA (GTX 1650 · 3 Seeds)", 25, bold=True)
    text(24, 52, "Parameter-matched models across associative recall, length extrapolation, and language modeling", 14, color=MUTED)

    # Panel 1: Associative Recall & Extrapolation (MQAR, NIAH-512, KV-Overwrite)
    p1_x = 24
    box(p1_x, 86, p1_x + 350, 396, 13, "white")
    text(p1_x + 20, 104, "ASSOCIATIVE MEMORY", 11, bold=True, color=SHRF)
    text(p1_x + 20, 124, "Recall & Extrapolation", 20, bold=True)
    text(p1_x + 20, 152, "Width 48 · ~56k params · 3-seed mean", 12, color=MUTED)

    tasks = [("MQAR", "mqar_mean"), ("NIAH 96->512", "niah_512_mean"), ("KV-Overwrite", "overwrite_mean")]
    models = [("local_only", "Local", "#9aa9be"), ("gqa", "GQA", BASELINE), ("shrf_omega", "SHRF-Omega", SHRF)]
    for ti, (tlabel, key) in enumerate(tasks):
        base_y = 186 + ti * 62
        text(p1_x + 20, base_y, tlabel, 12, bold=True)
        for mi, (mkey, mname, mcol) in enumerate(models):
            val = assoc[mkey][key]
            by = base_y + 18 + mi * 12
            box(p1_x + 92, by, p1_x + 296, by + 9, 4, "#e5ebf3")
            w = max(4, 204 * val)
            box(p1_x + 92, by, p1_x + 92 + w, by + 9, 4, mcol)
            text(p1_x + 20, by + 4, mname, 10, color=MUTED, anchor="lm")
            text(p1_x + 332, by + 4, f"{val*100:5.1f}%", 10, bold=(mkey == "shrf_omega"), color=INK, anchor="rm")

    # Panel 2: Long-context BPB curve (0 -> 2048 bytes)
    p2_x = 395
    box(p2_x, 86, p2_x + 350, 396, 13, "white")
    text(p2_x + 20, 104, "LONG-CONTEXT BPB ↓", 11, bold=True, color=SHRF)
    text(p2_x + 20, 124, "0 -> 2,048 Bytes Prefix", 20, bold=True)
    text(p2_x + 20, 152, "Lower bits/byte is better · 99k params", 12, color=MUTED)

    gx0, gx1, gy0, gy1 = p2_x + 48, p2_x + 328, 194, 344
    prefixes = ["0", "256", "512", "1024", "2048"]
    y_min, y_max = 2.6, 4.6
    for y_val in (2.8, 3.2, 3.6, 4.0, 4.4):
        yy = gy1 - (y_val - y_min) / (y_max - y_min) * (gy1 - gy0)
        draw.line((gx0 * SCALE, yy * SCALE, gx1 * SCALE, yy * SCALE), fill="#e5ebf3", width=SCALE)
        text(gx0 - 6, yy, f"{y_val:.1f}", 10, color=MUTED, anchor="rm")
    for pi, plab in enumerate(prefixes):
        xx = gx0 + pi / (len(prefixes) - 1) * (gx1 - gx0)
        text(xx, gy1 + 10, plab, 10, color=MUTED, anchor="mt")

    for mkey, mname, mcol in models:
        pts = []
        for pi, plab in enumerate(prefixes):
            val = mem_comp[mkey]["context_bpb_mean"][plab]
            xx = gx0 + pi / (len(prefixes) - 1) * (gx1 - gx0)
            yy = gy1 - (val - y_min) / (y_max - y_min) * (gy1 - gy0)
            pts.append((xx * SCALE, yy * SCALE))
        draw.line(pts, fill=mcol, width=3 * SCALE)
        for px, py in pts:
            r = 3.5 * SCALE
            draw.ellipse((px - r, py - r, px + r, py + r), fill=mcol)
        end_val = mem_comp[mkey]["context_bpb_mean"]["2048"]
        if mkey == "local_only":
            text(gx1 - 2, pts[-1][1] / SCALE + 8, f"{mname}: {end_val:.2f}", 10, bold=True, color=mcol, anchor="rt")
        else:
            text(gx1 - 2, pts[-1][1] / SCALE - 10, f"{mname}: {end_val:.2f}", 10, bold=True, color=mcol, anchor="rb")
    text(p2_x + 20, 372, "GQA collapses (+1.10 bpb); SHRF-Omega stays flat", 11, bold=True, color=MUTED)

    # Panel 3: Short-Context LM BPB & Speed
    p3_x = 766
    box(p3_x, 86, p3_x + 350, 396, 13, "white")
    text(p3_x + 20, 104, "LANGUAGE & SPEED", 11, bold=True, color=SHRF)
    text(p3_x + 20, 124, "Validation BPB & tok/s", 20, bold=True)
    text(p3_x + 20, 152, "Python docs (ctx=96) · 180 updates", 12, color=MUTED)

    for idx, (mkey, mname, mcol) in enumerate(models):
        y = 192 + idx * 58
        bpb = mem_comp[mkey]["val_bpb_mean"]
        tps = mem_comp[mkey]["train_tokens_per_second_mean"]
        text(p3_x + 20, y, mname, 13, bold=True, color=INK)
        text(p3_x + 330, y, f"{bpb:.3f} bpb  |  {tps:,.0f} tok/s", 12, bold=(mkey == "shrf_omega"), color=INK, anchor="rt")
        box(p3_x + 20, y + 22, p3_x + 330, y + 32, 5, "#e5ebf3")
        # Show inverted quality bar so shorter BPB -> longer/better bar
        score = max(0.15, min(1.0, (3.4 - bpb) / (3.4 - 2.5)))
        box(p3_x + 20, y + 22, p3_x + 20 + 310 * score, y + 32, 5, mcol)
    text(p3_x + 20, 372, "Beats GQA by 0.30 bpb & 1.38 bpb at ctx=2048", 11, bold=True, color=SHRF)

    output.parent.mkdir(parents=True, exist_ok=True)
    image.resize((width, height), Image.Resampling.LANCZOS).save(output, optimize=True)


def main():
    memory = result("complexity")
    reference = next(row for row in memory["contexts"] if row["tokens"] == 128_000)
    gqa = reference["gqa8"]["kv_bytes"] / 1e9
    compact = memory["contextual_local"]["shrf"]["hot_fp32_bytes"] / 1e9
    old = next(row["tokens_s"] for row in result("prefill_v1")["rows"] if row["length"] == 4096)
    new = next(row["tokens_s"] for row in result("prefill")["rows"] if row["length"] == 4096)
    recall = result("needle_blocks")["runs"]

    def recall_entry(key, label):
        row = recall[key]["accuracy_512"]
        targets = row["targets"]
        hits = round(row["accuracy"]*targets)
        return label, hits/targets, f"{hits}/{targets}"

    image = Image.new("RGB", (1140*SCALE, 380*SCALE), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((24*SCALE, 26*SCALE), "SHRF benchmark snapshot",
              font=font(31, True), fill=INK, anchor="lt")
    panel(draw, 24, "MODELED", "Resident memory", "128k tokens · d=4096 · 32 layers",
          (("GQA-8", gqa, f"{gqa:.2f} GB"), ("Compact SHRF", compact, f"{compact:.3f} GB")),
          f"{gqa/compact:.1f}× ratio · cold archive excluded")
    panel(draw, 395, "MEASURED", "GPU prefill", "4,096 tokens · d=512 · GTX 1650",
          (("Previous SHRF",old,f"{old:,.0f} tok/s"), ("Current SHRF",new,f"{new:,.0f} tok/s")),
          f"{new/old:.2f}× throughput · one layer")
    panel(draw, 766, "SYNTHETIC", "Long-range recall", "512 tokens · random payloads",
          (recall_entry("local_only","Local filter only"), recall_entry("shrf_gated","Gated SHRF")),
          "128 fresh episodes per model")
    output = ROOT / "docs" / "assets" / "benchmarks.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    image.resize((1140, 380), Image.Resampling.LANCZOS).save(output, optimize=True)
    memory_figure(memory, compact, output.with_name("resident-memory.png"))
    omega_figure(output.with_name("omega-benchmarks.png"))


if __name__ == "__main__":
    main()
