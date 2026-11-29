"""v4 main figure (forest) and second figure (flip rate vs base margin). POST HOC. Print figures (PNG + PDF), light surface only."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

import v4_lib as L  # noqa: E402

INK, MUTE, GRID = "#0b0b0b", "#6b6a65", "#e4e3de"
VC = {"larger": ("#eb6834", "o"), "smaller": ("#2a78d6", "s"), "equivalent": ("#1baf7a", "D"), "inconclusive": ("#8a8983", "X")}
SER = {"noise": ("#0b0b0b", "--"), "gptq": ("#2a78d6", "-"), "awq": ("#eb6834", "-"), "bnb4": ("#1baf7a", "-")}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTE, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": INK, "font.family": "DejaVu Sans"})


def forest():
    orig = L.read("core_orig.json")["results"]; core = L.read("core_main.json"); res, w3 = core["results"], core["w3"]
    groups = [("Letter scoring (options A–D listed in the prompt)", ["mmlu"]), ("Answer-text scoring", ["mmlu_cloze", *L.CS])]
    rows = []
    for title, bs in groups:
        rows.append(("head", title))
        for b in bs:
            for fam in L.FAMS:
                r = res.get(f"{fam}|{b}")
                if r:
                    for q in L.W4:
                        if q in r["methods"]:
                            rows.append(("cell", fam, b, q, r))
    H = len(rows)
    fig, ax = plt.subplots(figsize=(8.6, 0.21 * H + 1.7))
    y = H
    ticks, labels = [], []
    for row in rows:
        y -= 1
        if row[0] == "head":
            ax.text(-0.005, y, row[1], transform=ax.get_yaxis_transform(), ha="right", va="center", fontweight="bold", fontsize=8.5); ax.axhline(y, color=GRID, lw=.6); continue
        _, fam, b, q, r = row
        m = r["methods"][q]; e = m["excess_mean"]["pooled"]; v = m["verdicts"]["flip_excess"]
        it, cr = e["item"], e["crossed"]
        vd = v.get("verdict_crossed", v["verdict_item"])
        k = vd if vd != "real" else ("larger" if it["est"] > 0 else "smaller")
        col, mk = VC[k]
        mg = 100 * r["margins"]["flip_excess"]
        if np.isfinite(mg):
            ax.add_patch(Rectangle((-mg, y - .5), 2 * mg, 1, color="#eeece6", lw=0, zorder=0))
        if cr:
            ax.plot([100 * cr["lo"], 100 * cr["hi"]], [y, y], color=col, lw=1, zorder=2, solid_capstyle="butt")
        ax.plot([100 * it["lo"], 100 * it["hi"]], [y, y], color=col, lw=4.2, alpha=.45, zorder=2, solid_capstyle="butt")
        ax.plot(100 * it["est"], y, mk, color=col, ms=5, mec="white", mew=.7, zorder=4)
        if b == "mmlu":
            o = orig[f"{fam}|{b}"]["methods"][q]["excess_mean"]["pooled"]["item"]
            ax.plot(100 * o["est"], y, "o", mfc="white", mec=MUTE, ms=5, mew=1, zorder=3)
        s = r.get("shot_switch"); w = w3.get(f"{fam}|{b}")
        if s:
            ax.plot(100 * s["excess"], y, marker="|", color=INK, ms=8, mew=1.3, zorder=3)
        if w and q == "gptq":
            x = 100 * w["excess"]
            if x <= 24:
                ax.plot(x, y, marker="^", color="white", mec=INK, ms=6, mew=1, zorder=3)
            else:
                ax.annotate(f"W3 {x:.0f}", (23.2, y), fontsize=6.5, color=MUTE, va="center", ha="right")
        ticks.append(y); labels.append(f"{L.NAME[b]} · {'Llama' if fam == 'llama' else 'Qwen'} · {L.NAME[q]}")
    ax.axvline(0, color=INK, lw=.8, zorder=1)
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7); ax.set_ylim(-.7, H - .3)
    lo = min(100 * min(m["excess_mean"]["pooled"]["item"]["lo"], (m["excess_mean"]["pooled"]["crossed"] or m["excess_mean"]["pooled"]["item"])["lo"]) for r in res.values() for m in r["methods"].values())
    ax.set_xlim(lo - 1, 24); ax.grid(axis="x", color=GRID, lw=.5); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Compression flips minus prompt-noise flips (percentage points; mean over noise sources)")
    h = [Line2D([], [], color=c, marker=mk, ls="", ms=5, label={"larger": "real: compression flips MORE", "smaller": "real: compression flips FEWER", "equivalent": "equivalent to prompt noise", "inconclusive": "inconclusive"}[k]) for k, (c, mk) in VC.items()]
    h += [Line2D([], [], color=MUTE, lw=4.2, alpha=.5, label="95% CI, items only (these prompts)"), Line2D([], [], color=MUTE, lw=1, label="95% CI, items × prompts (crossed)"), Patch(color="#eeece6", label="equivalence band (SD of noise-pair flip rates)"),
          Line2D([], [], marker="o", mfc="white", mec=MUTE, ls="", ms=5, label="MMLU, original 6 draws"), Line2D([], [], marker="|", color=INK, ls="", ms=8, mew=1.3, label="base 0-shot ↔ 3-shot excess"), Line2D([], [], marker="^", color="white", mec=INK, ls="", ms=6, label="GPTQ-W3 excess")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(.55, 0))
    fig.tight_layout(rect=(0, 1.0 / (0.21 * H + 1.7), 1, 1))
    for x in ("png", "pdf"):
        fig.savefig(L.FIG / f"fig1_forest.{x}", dpi=200)
    plt.close(fig)


def margin():
    a3 = L.read("a3_margin.json")["curves"]
    bs = [b for b in ("mmlu", "mmlu_cloze", *L.CS) if any(f"{f}|{b}" in a3 for f in L.FAMS)]
    nc = 4; nr = int(np.ceil(len(bs) / nc))
    for fam in L.FAMS:
        fig, axs = plt.subplots(nr, nc, figsize=(10.4, 2.5 * nr + .5), squeeze=False)
        for ax, b in zip(axs.ravel(), bs):
            c = a3.get(f"{fam}|{b}")
            if not c:
                ax.axis("off"); continue
            x = np.arange(1, 11)
            for k in ("noise", "gptq", "awq", "bnb4"):
                if k in c:
                    col, ls = SER[k]
                    f, lo, hi = (100 * np.array(c[k][z]) for z in ("flip", "lo", "hi"))
                    ax.fill_between(x, lo, hi, color=col, alpha=.12, lw=0); ax.plot(x, f, color=col, ls=ls, lw=1.8 if k != "noise" else 1.6, marker="o", ms=3)
            ax.set_title(f"{L.NAME[b]} ({L.FORMAT[b]})", fontsize=9, color=INK); ax.set_xticks([1, 5, 10]); ax.grid(color=GRID, lw=.5); ax.set_ylim(0, None)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        for ax in axs.ravel()[len(bs):]:
            ax.axis("off")
        for ax in axs[:, 0]:
            ax.set_ylabel("answers flipped (%)")
        fig.supxlabel("decile of the base model's margin (1 = near-tie)", fontsize=8)
        fig.legend(handles=[Line2D([], [], color=SER[k][0], ls=SER[k][1], lw=1.8, marker="o", ms=3, label={"noise": "prompt noise (base vs base)"}.get(k, L.NAME.get(k))) for k in SER], loc="upper center", ncol=4, fontsize=8, frameon=False)
        fig.suptitle(" "); fig.tight_layout(rect=(0, 0, 1, .96))
        for x in ("png", "pdf"):
            fig.savefig(L.FIG / f"fig2_flip_vs_margin_{fam}.{x}", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    L.FIG.mkdir(parents=True, exist_ok=True)
    forest(); margin(); print("figures ok")
