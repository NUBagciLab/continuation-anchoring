# Running the experiments

- [Setup](#setup)
- [Stages](#stages)
- [Settings of the reported runs](#settings-of-the-reported-runs)
- [Statistics, tables and figure](#statistics-tables-and-figure)
- [Stopping and resuming](#stopping-and-resuming)
- [Tests](#tests)

## Setup

The reported runs used Python 3.12, PyTorch 2.6.0+cu124, torchvision 0.21.0 and Transformers 4.57.1 on Linux, with one NVIDIA GPU per
model, bfloat16 weights and SDPA attention.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-models.txt
```

`prepare` downloads the pinned checkpoints from Hugging Face into its normal cache, and checks on the CPU that a reply can start with
given text. Gemma 3 asks each user to accept its license on Hugging Face first.

```bash
python run.py prepare --models all          # or, for example: --models qwen3-vl-4b qwen3-vl-8b
```

| Slug | Checkpoint |
|---|---|
| `qwen3-vl-2b`, `qwen3-vl-4b`, `qwen3-vl-8b` | Qwen/Qwen3-VL-{2B,4B,8B}-Instruct |
| `qwen2.5-vl-3b`, `qwen2.5-vl-7b` | Qwen/Qwen2.5-VL-{3B,7B}-Instruct |
| `internvl3.5-4b`, `internvl3.5-8b` | OpenGVLab/InternVL3_5-{4B,8B}-HF |
| `gemma-3-4b` | google/gemma-3-4b-it |
| `pixtral-12b` | mistral-experimental/pixtral-12b |

[configs/models.json](../configs/models.json) has the exact revisions. All other settings and all prompt texts are in the other files
of [configs/](../configs): `charts` (the chart families), `drafts` (question prompt, token limits), `placement` (draft positions),
`strategies` (cues and sampling), `probe` and `steering`.

## Stages

Each stage reads the outputs of earlier ones and writes to `runs/<stage>/<model>/`. This order works for every model:

```bash
python run.py traces            --models qwen3-vl-4b --gpu 0
python run.py placement         --models qwen3-vl-4b --gpu 0
python run.py strategies-200    --models qwen3-vl-4b --gpu 0
python run.py strategies        --models qwen3-vl-4b --gpu 0
python run.py probe             --models qwen3-vl-4b --gpu 0
python run.py steering          --models qwen3-vl-4b --gpu 0
python run.py later-cuts        --models qwen3-vl-4b --gpu 0
python run.py likelihood        --models qwen3-vl-4b --gpu 0 --continuations
python run.py mediation         --models qwen3-vl-4b --gpu 0
python run.py natural           --models qwen3-vl-4b --gpu 0
python run.py natural-detection --models qwen3-vl-4b --gpu 0
```

| Stage | What it does | Needs | Paper | Results for |
|---|---|---|---|---|
| `traces` | the model answers every chart; correct answers become drafts | `prepare` | §2 | – |
| `placement` | the same drafts in every position, and the check sentence | `traces` | Table 1, §3 | all nine models |
| `strategies-200` | sampling, think, `Wait,`, reflect on 200 families | `traces`, `placement` | `Wait,` in Table 2 | all but Gemma 3 |
| `strategies` | the same on all families | `traces`, `placement` | Table 3, §5 | all but Gemma 3 |
| `probe` | hidden states and a linear probe for each layer | `placement`, `strategies` | Figure 2, §4, Table 4 | all nine models |
| `steering` | directions, steering and ablation | `placement`, `strategies` | Table 5, §7 | Qwen3-VL 4B/8B, InternVL3.5 8B, Qwen2.5-VL 7B, Gemma 3, Pixtral |
| `later-cuts` | drafts cut later, forced position, other cues | `traces`, `placement`, `strategies-200` | Table 2, §3–§5 | Qwen3-VL, Qwen2.5-VL, InternVL3.5 |
| `likelihood` | likelihood of the edited values; unlabeled charts | `placement` | §4, Table 4 | all but Gemma 3 |
| `mediation` | `Wait,` and v_C without the contradiction direction | `placement`, `strategies`, `steering` | Table 5, §7 | Qwen3-VL 4B/8B, InternVL3.5 8B, Qwen2.5-VL 7B |
| `natural` | the models' own misreadings of unlabeled charts | `prepare` | §9 | Qwen3-VL 4B/8B, Qwen2.5-VL 7B |
| `natural-detection` | likelihood and probe on those misreadings | `natural` | §9 | Qwen3-VL 4B/8B, Qwen2.5-VL 7B |

Useful options:

- `--dry-run` prints the commands without running them.
- `--quick` (for `traces`, `placement` and both `strategies` stages) uses 24 families and writes to `runs/quick/`.
- `python -m anchoring.stages.<stage> --help` lists the options of a stage and the files that it writes.

## Settings of the reported runs

Batch sizes, set with `--batch-size`:

| Model | `traces` | `placement` | `strategies-200` | `strategies` | `probe` | `steering` |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-VL 2B | 16 | 16 | 16 | 16 | 8 | – |
| Qwen3-VL 4B | 1 | 16 | 16 | 16 | 8 | 16 |
| Qwen3-VL 8B | 16 | 16 | 16 | 8 | 8 | 16 |
| Qwen2.5-VL 3B | 16 | 16 | 16 | 16 | 8 | – |
| Qwen2.5-VL 7B | 8 | 16 | 16 | 16 | 8 | 16 |
| InternVL3.5 4B | 16 | 16 | 16 | 16 | 8 | – |
| InternVL3.5 8B | 8 | 16 | 16 | 16 | 8 | 16 |
| Pixtral 12B | 1 | 8 | 8 | 8 | 4 | 4 |

`later-cuts`, `mediation` and `natural` used 16; `likelihood` and `natural-detection` used 8, and 4 for Pixtral. The batch sizes of
Gemma 3 were not kept. `likelihood` also continued the drafts on unlabeled charts (`--continuations`) for Qwen3-VL 4B/8B,
Qwen2.5-VL 7B and InternVL3.5 8B.

- **Exact numbers.** Greedy decoding in bfloat16 can give a few different outputs with another GPU or batch size, so a rerun can
  differ from the paper by a few drafts. The stages compare some batched outputs with single ones and save the agreement.
- **Memory.** A smaller `--batch-size` needs less GPU memory, and a batch that does not fit is split. `probe` keeps the hidden states
  in main memory, about 13 GB for an 8B model.

## Statistics, tables and figure

This part needs no GPU. The analysis scripts read `runs/` and write `runs/analysis/`:

```bash
python analysis/placement_contrasts.py
python analysis/gate_probe.py
python analysis/gate_error_rates.py
python analysis/gate_likelihood.py
python analysis/wait_restatement.py
python analysis/natural_by_chart.py
python analysis/probe_scores.py
```

Each takes `--models` for a part of the models. The tables and Figure 2 read [results/](../results) by default; `--results runs` builds
them from a complete rerun:

```bash
python analysis/paper_tables.py --results runs --out runs/paper_tables.md
python analysis/tables.py       --results runs --out runs/tables
python analysis/figure2.py      --results runs --out runs/figure2.pdf
```

`supplement.pdf` is built with `latexmk -pdf supplement.tex` in `docs/`.

## Stopping and resuming

A stopped stage continues where it stopped when the same command runs again. It refuses to continue if the settings, code, data or
inputs have changed; choose another folder with `--runs`, or delete the stage's folder. A finished stage returns at once.

## Tests

```bash
python -m unittest discover -s tests -t .
```

The tests need no GPU and no model. Three of the test files need PyTorch. The others run without it:
`python -m unittest tests.test_traces tests.test_placement tests.test_strategies tests.test_backend`.
