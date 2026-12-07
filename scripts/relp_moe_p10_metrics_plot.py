"""Shared figure style for the p10-metrics figures (matplotlib, PNG). Colours: the reference categorical palette in fixed order;
methods carry colour + line style (secondary encoding), models carry colour + marker."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLACK, GREY, LGREY = "#1f1f1e", "#8a8984", "#b5b4ad"
# method -> (colour, line style, marker, width)
MSTYLE = {
    "exact_signed": (BLACK, "-", "D", 2.4), "exact": (BLACK, "--", "D", 1.6),
    "relp_signed": (PAL[0], "-", "o", 1.9), "relp_B": (PAL[0], ":", "o", 1.4), "relp": (PAL[0], ":", "o", 1.4),
    "grad": (PAL[1], ":", "^", 1.3), "path_grad": (PAL[1], ":", "v", 1.3),
    "path_relp": (PAL[0], ":", "s", 1.3),
    "ig_signed": (PAL[5], "-", "s", 2.2), "ig_inputs": (PAL[5], ":", "s", 1.4), "ig_inputs_std": (PAL[5], ":", "P", 1.3),
    "ig_act": (PAL[6], ":", "P", 1.4), "nom_relp_50": (PAL[0], "-.", "h", 1.4),
    "grad_signed": (PAL[1], "-", "^", 1.7), "path_grad_signed": (PAL[1], "--", "v", 1.7),
    "path_relp_signed": (PAL[0], "--", "s", 1.9), "ig_inputs_std_signed": (PAL[5], "--", "P", 1.8),
    "igact10_signed": (PAL[6], "-", "X", 1.9), "hybrid10_signed": (PAL[6], "--", "x", 1.7),
    "igact10": (PAL[6], ":", "X", 1.3), "hybrid10": (PAL[6], ":", "x", 1.3),
    "lu": (GREY, ":", None, 1.5), "random": (LGREY, "-.", None, 1.5),
}
MODEL_COLOR = {"qwen3": PAL[0], "mixtral": PAL[1], "mixtral22": PAL[7], "olmoe": PAL[2], "qwen3_4b": PAL[6], "mistral7b": PAL[3],
               "llama31_8b": PAL[4], "llamamoe2_top2": PAL[5], "llamamoe2_res": "#8a5a2b", "llama3_8b_instruct": GREY}
MODEL_MARK = {"qwen3": "o", "mixtral": "s", "mixtral22": "D", "olmoe": "^", "qwen3_4b": "v", "mistral7b": "P", "llama31_8b": "X",
              "llamamoe2_top2": "<", "llamamoe2_res": ">", "llama3_8b_instruct": "*"}

plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titleweight": "bold", "axes.titlesize": 10.5, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})


def style_axes(ax, grid_axis="both"):
    ax.grid(True, axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)
