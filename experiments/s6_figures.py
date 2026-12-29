"""Manuscript figures, all drawn from results/*.json and the trained models."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from stegocert.config import DATA, IMAGE_SIZE, PAYLOADS, RESULTS, ROOT

OUT = ROOT / "manuscript" / "figures"
W = 6.85                                   # full text width, inches
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                     "savefig.dpi": 600, "pdf.fonttype": 42, "savefig.bbox": "tight", "axes.linewidth": 0.7})
CH = {"jpeg": "Recompression", "messenger": "Messaging-style", "social": "Social-style", "envelope": "All three (envelope)",
      "repost": "Repeated reposting"}
METHOD = {"average": ("Average-based", "o", "#8a8a8a"), "simulate": ("Simulate and check", "s", "#b5651d"),
          "uncalibrated": ("Uncalibrated predictor", "^", "#7b5aa6"), "global": ("Conformal, fixed size", "D", "#5b8bb8"),
          "marginal": ("StegoCert, marginal", "v", "#1f5fa8"), "strict": ("StegoCert, strict", "P", "#0b6b4f")}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")       # vector copy for the journal
    plt.close(fig)


def fig_framework():
    fig, ax = plt.subplots(figsize=(W, 2.75))
    ax.set(xlim=(0, 100), ylim=(0, 40))
    ax.axis("off")

    def box(x, y, w, h, t, c="#ffffff", b=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=c, ec="#33413b", lw=0.8))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.8, weight="bold" if b else "normal", linespacing=1.25)

    def arrow(p, q, **k):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#33413b", shrinkA=0, shrinkB=0, **k))

    ax.text(0, 38, "Before sending (every image)", weight="bold", fontsize=8.5)
    box(0, 23, 14, 11, "Cover image,\nmessage,\npassphrase")
    box(18, 23, 17, 11, "Neural embedder\nat every\npayload size", "#e3ecf6")
    box(39, 23, 15, 11, "Sender-side\nchannel\nsimulation", "#e3ecf6")
    box(58, 23, 16, 11, "Recoverability\nscore per\npayload size", "#e3ecf6")
    box(78, 23, 22, 11, "Certified\nRecoverable Payload,\nor refusal", "#dff0e9", True)
    for a, b in ((14, 18), (35, 39), (54, 58), (74, 78)):
        arrow((a, 28.5), (b, 28.5))
    ax.text(0, 15.5, "Once per channel (calibration)", weight="bold", fontsize=8.5)
    box(0, 1, 20, 11, "Held-out images,\nfresh messages")
    box(26, 1, 24, 11, "Channel transmission\nand decoding:\nlost or recovered?", "#f6ece0")
    box(56, 1, 20, 11, "Conformal\ncalibration at\nrisk level α", "#f6ece0")
    arrow((20, 6.5), (26, 6.5))
    arrow((50, 6.5), (56, 6.5))
    arrow((76, 6.5), (89, 23), connectionstyle="angle,angleA=0,angleB=90,rad=0")
    ax.text(88, 13, "threshold", ha="right", fontsize=7.5)
    save(fig, "fig1_framework")


def fig_curves(N, Q):
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.5), sharey=True, layout="constrained")
    style = {"jpeg": ("#5b8bb8", "o", "-"), "messenger": ("#b5651d", "s", "-"), "social": ("#7b5aa6", "^", "-"),
             "envelope": ("#17211d", "D", "-"), "repost": ("#8a8a8a", "x", "--")}
    for ax, r, t in zip(axs, (N, Q), ("Neural embedder", "Quantisation-index modulation")):
        for c, (col, m, ls) in style.items():
            ax.plot(PAYLOADS, r["failure_curves"][c], color=col, marker=m, ls=ls, ms=4, lw=1.3, label=CH[c])
        ax.axhline(0.1, color="#666", lw=0.8, ls=":")
        ax.set(title=t, xlabel="Payload (bytes)", ylim=(-0.03, 1.03), xticks=(4, 12, 20, 32, 40, 48, 56))
    axs[0].set_ylabel("Share of messages lost")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=5, columnspacing=1.1, handletextpad=0.4)
    save(fig, "fig2_loss_by_payload")


def fig_validity(N):
    a = "0.1"
    fig, axs = plt.subplots(2, 4, figsize=(W, 3.9), sharey=True, sharex="row", layout="constrained")
    keys = list(METHOD)[::-1]
    for i, t in enumerate(("jpeg", "messenger", "social", "envelope")):
        r = N["main"][t][a]
        for y, k in enumerate(keys):
            _, m, c = METHOD[k]
            v = r[k]["lost_issued"]
            axs[0, i].plot([v["lo"], v["hi"]], [y, y], color=c, lw=1.6, alpha=0.6)
            axs[0, i].plot(v["mean"], y, m, color=c, ms=5, clip_on=False)
            d = r[k]["delivered"]
            axs[1, i].plot([0, d["mean"]], [y, y], color=c, lw=1.6, alpha=0.6)
            axs[1, i].plot(d["mean"], y, m, color=c, ms=5)
        axs[0, i].axvline(0.1, color="#333", lw=0.9, ls=":")
        axs[0, i].set_title(CH[t], fontsize=8.5)
        o = r["oracle"]["delivered"]["mean"]
        axs[1, i].axvline(o, color="#333", lw=0.9, ls="--")
        axs[0, i].set_yticks(range(len(keys)), [METHOD[k][0] for k in keys])
    for ax in axs.flat:
        ax.set_ylim(-0.6, len(keys) - 0.4)
        ax.tick_params(axis="y", length=0)
    axs[0, 0].set_xlim(left=-0.005)
    axs[1, 0].set_xlim(left=0)
    fig.supxlabel("Top: share of issued messages lost (dotted: target 10%).  "
                  "Bottom: mean bytes delivered per image (dashed: oracle).", fontsize=8.5)
    save(fig, "fig3_validity")


def fig_shift(N):
    rows, cols = ("jpeg", "messenger", "social", "envelope"), ("jpeg", "messenger", "social", "repost")
    M = np.array([[N["shift_channel"][r][c]["lost"]["mean"] for c in cols] for r in rows])
    fig, ax = plt.subplots(figsize=(4.4, 2.5), layout="constrained")
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=max(0.3, M.max()), aspect="auto")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{100 * M[i, j]:.1f}%", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 0.6 * im.get_clim()[1] else "#17211d", weight="bold" if M[i, j] > 0.1 else "normal")
    ax.set_xticks(range(4), ["Recom-\npression", "Messaging-\nstyle", "Social-\nstyle", "Repeated\nreposting"])
    ax.set_yticks(range(4), [CH[r] for r in rows])
    ax.set(xlabel="Channel actually used", ylabel="Certified for")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(im, label="Share of attempts lost", format=lambda v, _: f"{100 * v:.0f}%")
    save(fig, "fig5_channel_shift")


def fig_calibration(N):
    """Each certificate is judged by the loss it controls: solid = controlled, dashed = not controlled."""
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.5), layout="constrained")
    size = N["calibration_size"]
    for k in ("marginal", "strict"):
        lab, m, c = METHOD[k]
        n = [int(i) for i in size if k == "marginal" or size[i][k]["issued"]["mean"] > 0]
        for ax, metric, controls in ((axs[0], "lost", "marginal"), (axs[1], "lost_issued", "strict"), (axs[2], "delivered", None)):
            g = [size[str(i)][k][metric] for i in n]
            own = controls in (k, None)
            if controls:
                ax.fill_between(n, [100 * x["lo"] for x in g], [100 * x["hi"] for x in g], color=c, alpha=0.18 if own else 0.07, lw=0)
            ax.plot(n, [(100 if controls else 1) * x["mean"] for x in g], color=c, marker=m, ms=5, ls="-" if own else (0, (4, 2)),
                    mfc=c if own else "white", label=lab)
    for ax in axs[:2]:
        ax.axhline(10, color="#333", lw=0.9, ls=":")
        ax.set_ylim(0, 27)
    axs[0].set(ylabel="Lost, % of attempts", title="a  Marginal loss")
    axs[1].set(ylabel="Lost, % of issued", title="b  Strict loss")
    axs[2].set(ylabel="Bytes delivered per image", title="c  Utility", ylim=(0, None))
    for ax in axs:
        ax.set(xlabel="Calibration images", xticks=(20, 100, 200, 300), xlim=(5, 315))
    fig.legend(*axs[2].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, "fig6_calibration_size")


def fig_examples():
    from stegocert.images import luminance
    from stegocert.pipeline import StegoCert
    sc = StegoCert()
    # photographs from the BSDS part never used for training or calibration; first match in the fixed split order
    X, idx = np.load(DATA / f"bsds_{IMAGE_SIZE}.npy", mmap_mode="r"), np.load(DATA / "splits.npz")["shift"]
    from PIL import Image
    got, info = {}, []
    for i in idx:                    # one image of each kind: roomy, small, refused
        c, s = sc.certify(Image.fromarray(X[i]), "Meet 6pm", "demo", "envelope", 0.10, "strict")
        b = c["certified_recoverable_payload_bytes"]
        kind = "refused" if b == 0 else "small" if 4 <= b <= 8 else "large" if b >= 20 else None
        if kind and kind not in got:
            got[kind] = (X[i], s, b, c.get("psnr_db"))
        if len(got) == 3:
            break
    order = [k for k in ("large", "small", "refused") if k in got]
    fig, axs = plt.subplots(len(order), 3, figsize=(4.6, 1.55 * len(order)), layout="constrained", squeeze=False)
    for r, k in enumerate(order):
        x, s, b, p = got[k]
        info.append(dict(kind=k, bytes=b, psnr=p))
        axs[r, 0].imshow(x)
        axs[r, 0].set_ylabel(f"{b} bytes" if b else "Refused", fontsize=8.5)
        if s is not None:
            axs[r, 1].imshow(s)
            axs[r, 2].imshow(np.clip(0.5 + 10 * (luminance(s) - luminance(x)), 0, 1), cmap="gray", vmin=0, vmax=1)
        else:
            for a in axs[r, 1:]:
                a.text(0.5, 0.5, "not embedded", ha="center", va="center", transform=a.transAxes, color="#555")
    for a, t in zip(axs[0], ("Cover", "Stego", "Change ×10")):
        a.set_title(t, loc="center")
    for a in axs.flat:
        a.set(xticks=[], yticks=[])
        a.spines[:].set_visible(False)
    save(fig, "fig4_examples")
    json.dump(info, open(RESULTS / "examples.json", "w"))


def main():
    N, Q = (json.load(open(RESULTS / f"evaluation_{c}.json")) for c in ("neural", "qim"))
    fig_framework()
    fig_curves(N, Q)
    fig_validity(N)
    fig_shift(N)
    fig_calibration(N)
    fig_examples()
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
