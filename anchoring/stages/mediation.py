"""Does "Wait," or steering still work once the contradiction direction at the misread values is ablated? (Table 5)

    python run.py mediation --models qwen3-vl-8b --gpu 0

Runs both rechecks on the held-out own_continue drafts of the finished steering stage, with that direction (or a random plane)
mean-ablated at every decoder output but the last. The steering stage's own generations are reused as they are.
"""
from __future__ import annotations

import json
import shutil

from ..files import read_json, read_jsonl, write_jsonl
from ..placements import join
from ..probe import build_items
from ..steering import ablation_bases, compare, generation_records, load_settings, metrics, same_drafts
from . import Run, stage_arguments
from .probe import PLACEMENT_FILES, STRATEGY_FILES, outcomes
from .steering import Generator, SteeringBackend, load_vectors, token_means

REUSED = {"none": "test/none", "C": "test/C", "ablate_A_value": "ablation_own_continue/ablate_A_value",
          "ablate_random": "ablation_own_continue/ablate_random"}
ABLATED = ("A_value", "random")
CHECK_DRAFTS = 32


def combined(ablation: dict, steering: dict) -> dict:
    """Projection first, so the steering vector is added in full; later layers project its v_A component out again."""
    plan = dict(ablation)
    for state, step in steering.items():
        plan[state] = {"kind": "chain", "steps": [ablation[state], step]} if state in ablation else step
    return plan


def wait_records(records: list[dict], text: str) -> list[dict]:
    return [{**r, "placement": "wait_inline", "assistant_prefix": join(r["assistant_prefix"], text)} for r in records]


def main():
    args = stage_arguments(__doc__, batch_size=16).parse_args()
    settings = load_settings()
    run = Run(args, "mediation", settings, {"placement": PLACEMENT_FILES, "strategies": STRATEGY_FILES,
                                            "steering": ("vectors.npz", "selection.json", "split.json", "token_means_own_continue.npz")})
    steering, data, families = run.inputs["steering"], run.data["labeled"], run.families()
    records = read_jsonl(run.inputs["placement"] / "records.jsonl")
    items, _ = build_items(records, families, settings["texts"], settings, *outcomes(run))
    chosen = read_json(steering / "selection.json")["chosen"]["C"]
    test_own = generation_records(items, {r["id"]: r for r in records}, "own_continue", read_json(steering / "split.json")["test"])
    folder = run.out / "generations" / "reference"
    folder.mkdir(parents=True, exist_ok=True)
    for name, source in REUSED.items():
        if not (folder / f"{name}.jsonl").exists():
            shutil.copyfile(steering / "generations" / f"{source}.jsonl", folder / f"{name}.jsonl")
    with run.recorded():
        backend = run.load(SteeringBackend)
        ablated = range(1, backend.layer_info["states"] - 1)
        vectors = load_vectors(steering / "vectors.npz")
        center = token_means(backend, [], data, ablated, steering / "token_means_own_continue.npz")
        generate = Generator(backend, data, families, run.out, settings["max_new_tokens"], run.batch_size)
        steer_C = backend.add_plan(chosen["state"], vectors[f"C/{chosen['state']}"], chosen["alpha"], chosen["mode"])

        rows = {name: generate("reference", name, {}, test_own) for name in REUSED}
        # The rebuilt steering plan has to reproduce the steering stage's outputs.
        check = generate("check", "C", steer_C, test_own[:CHECK_DRAFTS])
        reference_C = {r["id"]: r for r in rows["C"]}
        agreement = sum(r["final_answer"] == reference_C[r["id"]]["final_answer"] for r in check) / len(check)
        if agreement < 0.8:
            raise ValueError(f"Rebuilt steering does not reproduce the steering stage: {agreement:.3f}")
        waited = wait_records(test_own, settings["texts"]["wait"])
        rows["wait"] = generate("wait", "none", {}, waited)
        for name in ABLATED:
            ablation = backend.project_plan({s: ablation_bases(vectors, "own_continue", s)[name] for s in ablated}, center)
            rows[f"C_ablate_{name}"] = generate("mediation", f"C_ablate_{name}", combined(ablation, steer_C), test_own)
            rows[f"wait_ablate_{name}"] = generate("wait", f"ablate_{name}", ablation, waited)
            print(json.dumps({"done": name, **metrics(rows[f"wait_ablate_{name}"])}), flush=True)
        same_drafts(rows)

        samples, seed = settings["bootstrap_samples"], settings["seed"]
        pick = lambda *names: {name: rows[name] for name in names}
        write_jsonl(run.out / "scored.jsonl", [{**r, "config": name} for name, group in rows.items() for r in group])
        run.finish({
            "drafts": len(test_own), "chosen_C": chosen, "check_C_final_answer_agreement": agreement,
            "metrics": {name: metrics(r) for name, r in rows.items()},
            "minus_none": compare(rows, "none", samples, seed),
            # Recheck with and without the values' contradiction direction.
            "C_ablated_minus_C": compare(pick("C", "C_ablate_A_value", "C_ablate_random"), "C", samples, seed),
            "wait_ablated_minus_wait": compare(pick("wait", "wait_ablate_A_value", "wait_ablate_random"), "wait", samples, seed),
            # What the recheck adds once the direction is gone.
            "C_minus_ablation_only": {name: compare(pick(f"ablate_{name}", f"C_ablate_{name}"), f"ablate_{name}", samples, seed)
                                      for name in ABLATED},
            "wait_minus_ablation_only": {name: compare(pick(f"ablate_{name}", f"wait_ablate_{name}"), f"ablate_{name}", samples, seed)
                                         for name in ABLATED},
        }, len(test_own))


if __name__ == "__main__":
    main()
