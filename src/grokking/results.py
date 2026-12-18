import csv
import json
import os
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from platform import python_version
from tempfile import mkdtemp

from matplotlib.ticker import MaxNLocator


NAMES = {"mnist": "MNIST", "fashion": "Fashion-MNIST", "addition": "Addition modulo 113",
         "division": "Division modulo 97", "parity": "Sparse parity", "imdb": "IMDb"}


def title(task, size, seed, *details):
    size_label = f"{size}% of pairs" if task in ("addition", "division") else f"{size} examples"
    settings = ", ".join([size_label, *details, f"seed {seed}"])
    return f"{NAMES[task]} ({settings})"


def time_axis(ax, steps):
    if steps > 100:
        ax.set_xscale("symlog", linthresh=100, linscale=.45)
        ax.set_xlabel("Training step (log scale after step 100)")
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.set_xlabel("Training step")


def project_root():
    # Jupyter starts next to the notebook, Slurm in the repository root.
    cwd = Path.cwd()
    if cwd.name == "code" and (cwd / "main.ipynb").is_file():
        return cwd.parent
    return cwd


def save(name, params, fig, **tables):
    source = Path(os.environ.get("GROKKING_NOTEBOOK", project_root() / "code" / f"{name}.ipynb"))
    files = Path(__file__).parent
    hashes = {p.name: sha256(p.read_bytes()).hexdigest()
              for p in sorted(files.iterdir()) if p.suffix in (".py", ".mplstyle")}
    if source.is_file():
        hashes[source.name] = sha256(source.read_bytes()).hexdigest()

    versions = {"python": python_version()}
    for package in ("torch", "numpy", "scipy", "scikit-learn", "matplotlib", "ipykernel",
                    "jupyterlab", "papermill", "umap-learn", "mutinfo", "fmmi", "flow-matching", "torchdiffeq"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue

    if "GROKKING_RUN" in os.environ:
        out = Path(os.environ["GROKKING_RUN"])
    else:
        runs = project_root() / "runs"
        runs.mkdir(exist_ok=True)
        out = Path(mkdtemp(prefix=f"{name}_", dir=runs))

    meta = dict(params, versions=versions, source_sha256=hashes)
    with (out / "params.json").open("x") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    for key, rows in tables.items():
        with (out / f"{key}.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=180)
    return out.name
