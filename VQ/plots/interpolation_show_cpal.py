"""CPAL Fig. 3A, adapted from plot_interpolation_results in S3Plus
VQ/plots/interpolation_show.ipynb (notebook at ef0b58d; tree b588007).

With native pipeline results, pass --results /path/to/S3Plus/VQ/exp.
In the paper checkout the default uses the bundled run-1 predictions and codebooks.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy

HERE = Path(__file__).resolve().parent
GROUPS = (("elpis", "elpis", "Interpolation map w/ ELPIS"),
          ("without", "without_symmetry", "Interpolation map w/o symmetry"))


def load_inputs(results):
    models = []
    if results is None:
        metadata = json.loads((HERE / "interpolation-codebooks.json").read_text())
        with (HERE.parent / "supplementary/numerical-interpolation-run1.csv").open() as f:
            stored = list(csv.DictReader(f))
    for prefix, group, title in GROUPS:
        if results is not None:
            directory = "2026.12.11_blue_dots_random30_" + ("elpis" if group == "elpis" else "nosym")
            record = json.loads((results / directory / "PIPELINE_EVAL/run_01.json").read_text())
            if record["run"] != 1 or record["split_seed"] != 20251006:
                raise ValueError("Expected the matched random-30% run 1 for " + group)
            print(group, record["checkpoint"], record["checkpoint_sha256"], flush=True)
            dictionary = [entry[0] for entry in record["codebook"]]
            prototypes = record["integer_code_ids"]
            rows = [(a / 2, b / 2, c, target) for a, b, c, target in
                    record["predictions_interpolation_train_neighbors"]]
        else:
            profile = metadata["models"][prefix]
            dictionary = profile["scalar_codebook"]
            prototypes = profile["integer_code_ids"]
            rows = [(float(r["first"]), float(r["second"]), int(r[prefix + "_prediction"]),
                     int(r[prefix + "_target"])) for r in stored]
        models.append((title, decode(rows, dictionary, prototypes)))
    queries = [{(a, b) for a, b, _, _ in rows} for _, rows in models]
    if queries[0] != queries[1] or len(queries[0]) != 106:
        raise ValueError("Expected the same 106 distinct training-adjacent queries.")
    return models


def decode(rows, dictionary, prototypes):
    if len(rows) != 106 or len(prototypes) != 21 or len(set(prototypes)) != 21:
        raise ValueError("Unexpected number of predictions or integer prototypes.")
    occupied = {code: label for label, code in enumerate(prototypes)}
    weights = np.asarray(dictionary)
    indices = np.arange(len(weights) ** 2)
    positions = np.column_stack((weights[indices // len(weights)], weights[indices % len(weights)]))
    integers = positions[prototypes]
    outputs = []
    for a, b, prediction, target in rows:
        if target != prototypes[int(a + b)]:
            raise ValueError("Target code disagrees with the encoded integer sum.")
        exact = prediction in occupied
        if exact:
            value = occupied[prediction]
        else:
            # Prototypes are in integer order, so argmin breaks ties toward the smaller integer.
            value = int(np.argmin(np.sum((integers - positions[prediction]) ** 2, axis=1)))
        outputs.append((a, b, value, exact))
    return outputs


def plot_interpolation_results(ax, rows, title):
    # The source notebook groups by the second addend and sorts each polyline by the first.
    groups_raw = defaultdict(list)
    coincident = defaultdict(list)
    for a, b, c, exact in rows:
        groups_raw[b].append((a, c, exact))
        coincident[a, c].append(b)
    sorted_B = sorted(groups_raw)
    cmap = plt.get_cmap("tab20")
    color = {b: cmap(i % 20) for i, b in enumerate(sorted_B)}

    offsets = {}
    for (a, c), seconds in coincident.items():
        for j, b in enumerate(sorted(seconds)):
            offsets[a, b] = .34 * (j - (len(seconds) - 1) / 2)
    for b in sorted_B:
        points = sorted(groups_raw[b])
        A_line = np.array([a for a, _, _ in points])
        C_line = np.array([c for _, c, _ in points])
        # The original colored polyline and its dashed ideal y = A + b.
        ax.plot(A_line, C_line, "-", lw=1.25, color=color[b], label=f"{b:.1f}", zorder=2)
        ax.plot(A_line, A_line + b, "--", lw=.85, color=color[b], alpha=.5, zorder=1)
        # Keep lines at the measured coordinates. Separate coincident markers only.
        marker_x = [a + offsets[a, b] for a, _, _ in points]
        faces = [color[b] if exact else "white" for _, _, exact in points]
        ax.scatter(marker_x, C_line, s=15, facecolors=faces, edgecolors=color[b],
                   linewidths=1.05, zorder=3)

    ax.set(xlim=(-.35, 20.25), ylim=(.15, 20.6))
    ax.set_xticks(np.arange(.5, 20, 1))
    ax.set_yticks(np.arange(1, 21))
    ax.tick_params(labelsize=7.8, length=2.3, pad=2, width=.65)
    ax.set_xlabel("1st input (addend)", fontsize=12, labelpad=3)
    ax.set_ylabel("Sum", fontsize=12, labelpad=2)
    ax.set_title(title, fontsize=13, pad=4)
    ax.grid(True, ls=":", lw=.6, alpha=.3)
    # Stack the color key and marker key in the empty lower-right triangle.
    color_anchor = offset_copy(ax.transAxes, fig=ax.figure, y=33, units="points")
    color_key = ax.legend(fontsize=8.8, ncol=3, frameon=False, loc="lower right",
                          bbox_to_anchor=(1, 0), bbox_transform=color_anchor,
                          title="2nd input (addend)", title_fontsize=10.5, handlelength=1.45,
                          columnspacing=.85, handletextpad=.35, labelspacing=.24, borderaxespad=.45)
    ax.add_artist(color_key)
    keys = [Line2D([], [], ls="none", marker="o", ms=5, mfc=face, mec="#333333")
            for face in ("#333333", "white")]
    keys.append(Line2D([], [], ls="--", lw=1, color="#777777"))
    ax.legend(keys, ["Exact integer code", "Nearest integer code", "Correct sum"],
              loc="lower right", frameon=False, fontsize=8.8, handlelength=1.45,
              handletextpad=.35, labelspacing=.20, borderaxespad=.45)
    for spine in ax.spines.values():
        spine.set_linewidth(.75)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE.parent / "exp", help="S3Plus VQ/exp directory containing the matched pipeline outputs")
    parser.add_argument("--output", type=Path, default=HERE / "interpolation-trajectories.pdf")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.9, 4.30))
    for ax, (title, rows) in zip(axes, load_inputs(args.results)):
        plot_interpolation_results(ax, rows, title)
        print(title, Counter((exact, c == a+b) for a, b, c, exact in rows), flush=True)
    fig.subplots_adjust(left=.045, right=.995, bottom=.106, top=.925, wspace=.12)
    fig.savefig(args.output, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
