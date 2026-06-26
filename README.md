# NAR-GT: Neural Algorithmic Reasoning for Nash Equilibrium

Computing approximate Nash equilibria of normal-form games with a graph neural
network that **imitates an iterative solver**. A weight-shared recurrent
processor is applied over the actions of a game, refining a strategy profile
step by step, the way a classical equilibrium-finding algorithm would.

This repository accompanies the MPhil dissertation of the same name and
contains the submitted research code, an interactive visualiser, and the
written outputs.

### 🔗 [**Live interactive visualiser →**](https://mateuszkor.github.io/NAR-GT-official/)

📄 [Dissertation (PDF)](docs/dissertation.pdf) &nbsp;·&nbsp;
🖥️ [Presentation (PDF)](docs/presentation.pdf) &nbsp;·&nbsp;
🧩 [Code documentation](CODE.md)

---

## The visualiser

Pick a game (or enter your own) and watch the model solve it across its 30
recurrent steps. The panels show, at each step, the predicted strategies, where
the model is paying attention, its internal state, and how far the current
strategy is from a true equilibrium (the Nash gap).

- The **online version** (link above) is fully static — it runs precomputed
  trajectories with Plotly.js, hosted free on GitHub Pages.
- The **local version** (`dashboard/app.py`) runs the model live and adds manual
  matrix entry, so you can type in any game and watch it being solved.

### Run the visualiser locally

```bash
python -m venv venv && source venv/bin/activate
pip install -r dashboard/requirements.txt
python dashboard/app.py
# open http://127.0.0.1:8050
```

The model checkpoint and a small set of example games ship with the app, so no
training or data generation is needed to run it.

## Repository layout

```
src/            Submitted model and data code (PyTorch + JAX baselines)
scripts/        Training, evaluation, and plotting scripts
slurm/          Cluster job scripts used for the dissertation runs
dashboard/      Interactive visualiser
  app.py          Local Dash app (live inference + manual entry)
  engine.py       Loads the model and captures per-step internals
  build_static.py Precomputes trajectories for the static site
  model/          The H4 K30 self-supervised checkpoint
  data/           Small example-game pools
docs/           The GitHub Pages site (the static visualiser) + the two PDFs
CODE.md         Full instructions for reproducing every table and figure
```

## Reproducing the dissertation results

The submitted code retrains every learned method and regenerates every table
and figure. See [**CODE.md**](CODE.md) for the full model roster, environment
setup (including the separate JAX environment for the NfgTransformer baseline),
and per-experiment commands. Quick start:

```bash
pip install -r requirements.txt
```

## Rebuilding the static site

If you change the model or the example library, regenerate the precomputed
trajectories the website animates:

```bash
source venv/bin/activate
python dashboard/build_static.py   # writes docs/data/
```

## Citation

A subset of this work (two-player zero-sum games with Fictitious Play trace
supervision) appears as:

```bibtex
@inproceedings{korytkowski2026nargt,
  title     = {Neural Algorithmic Reasoning for Nash Equilibrium},
  author    = {Korytkowski, Mateusz Kuba and Georgiev, Dobrik and
               Buffelli, Davide and Li{\`o}, Pietro},
  booktitle = {ICML 2026 Workshop on New Frontiers in Game-Theoretic Learning
               (NExT-Game)},
  year      = {2026}
}
```

## License

Code is released under the [MIT License](LICENSE). The PDF documents in `docs/`
are © 2026 Mateusz Kuba Korytkowski, all rights reserved.
