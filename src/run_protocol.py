"""Relance cohérente de A, B, RotNet, C et D, sans remplacer les anciens résultats.

Vérifier : python -m src.run_protocol --check-only
Lancer : python -m src.run_protocol
Reprendre les tâches non terminées : python -m src.run_protocol --resume
"""

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

# Verrou système : macOS/Linux ou Windows, libéré à la fermeture du processus.
if os.name == "nt":
    import msvcrt
else:
    import fcntl

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
import torchvision

from .data import load_mnist, load_labeled_subset
from .models import SmallCNN
from .protocol import ROOT, SEEDS, file_hash, provenance


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def check_inputs():
    """Contrôles structurels et empreintes avant tout entraînement."""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    pool, test = load_mnist(ROOT / "data", ROOT / "splits/pool_seed42.npz", download=False)
    assert len(pool) == 40000 and len(test) == 10000
    splits = {}
    for seed in SEEDS:
        _, indices = load_labeled_subset(ROOT / f"splits/labels_seed{seed}.npz", pool.dataset)
        splits[str(seed)] = {"indices": indices.tolist(), "provenance": provenance(seed)}
    with torch.no_grad():
        images = torch.stack([pool[i][0] for i in range(2)])
        assert images.shape == (2, 1, 28, 28) and 0 <= images.min() <= images.max() <= 1
        assert SmallCNN(10)(images).shape == (2, 10)
    return {
        "environment": {"python": platform.python_version(), "executable": sys.executable,
                        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                        "numpy": np.__version__, "matplotlib": matplotlib.__version__,
                        "device": "cpu", "threads": 2, "deterministic_algorithms": True},
        "data": provenance(), "splits": splits,
        "source_sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in sorted((ROOT / "src").glob("*.py"))},
    }


def tasks(output):
    """Réglages fixés avant la relance ; A reste hors budget des 100 labels."""
    jobs = [{"name": "A_seed42", "kind": "A", "seed": 42,
             "folder": "reference_supervisee_40000_labels"}]
    for seed in SEEDS:
        jobs += [{"name": f"B_seed{seed}", "kind": "B", "seed": seed, "folder": "baseline_B"},
                 {"name": f"RotNet_seed{seed}", "kind": "RotNet", "seed": seed, "folder": f"rotnet/seed{seed}"}]
        for mode, prefix in (("frozen", "C_gele"), ("finetune", "D_finetuning")):
            jobs.append({"name": f"{prefix}_seed{seed}", "kind": "transfer", "seed": seed,
                         "mode": mode, "folder": f"transfer/{prefix}_seed{seed}"})
    return jobs


def execute_task(job, output):
    """Même interpréteur et CPU pour tous ; aucun checkpoint historique réutilisé."""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    seed = job["seed"]
    folder = output / job["folder"]
    if job["kind"] == "A":
        from .train_supervised import train_reference
        pool, test = load_mnist(ROOT / "data", ROOT / "splits/pool_seed42.npz", download=False)
        train_reference(pool, test, output_dir=folder, seed=seed, epochs=30, batch_size=128,
                        learning_rate=1e-3, device="cpu")
    elif job["kind"] == "B":
        from .train_baseline import train_baseline
        train_baseline(seed=seed, output_dir=folder, epochs=30, batch_size=20, lr=1e-3)
    elif job["kind"] == "RotNet":
        from .pretrain_rotnet import pretrain_rotnet
        pretrain_rotnet(seed=seed, output_dir=folder, epochs=30, batch_size=64, lr=1e-3,
                        resume=(folder / "rotnet.pt").is_file())
    else:
        from .transfer_learning import train_transfer
        train_transfer(mode=job["mode"], seed=seed, epochs=30, batch_size=20,
                       lr_head=1e-3, lr_features=1e-4, device="cpu", output_dir=folder,
                       features_path=output / f"rotnet/seed{seed}/features.pt",
                       labels_path=ROOT / f"splits/labels_seed{seed}.npz")


def validate_campaign(output, expected):
    """Refuse une comparaison mélangeant données, versions ou checkpoints différents."""
    from .compare import load_results
    data = load_results(output)
    for method in ("A", "B", "C", "D"):
        required = (42,) if method == "A" else SEEDS
        for seed in required:
            r = data[method][str(seed)]
            cfg = r["config"]
            reference = expected["data"] if method == "A" else expected["splits"][str(seed)]["provenance"]
            if cfg["provenance"] != reference:
                raise ValueError(f"Provenance différente pour {method}, graine {seed}.")
            if [row["epoch"] for row in r["training_history"]] != list(range(1, 31)):
                raise ValueError(f"Historique incomplet pour {method}, graine {seed}.")
            if method in ("C", "D"):
                source = output / f"rotnet/seed{seed}/features.pt"
                if cfg["source_checkpoint_sha256"] != file_hash(source):
                    raise ValueError("Le transfert n’utilise pas le nouveau checkpoint RotNet.")
    for seed in SEEDS:
        folder = output / f"rotnet/seed{seed}"
        cfg = json.loads((folder / "config.json").read_text())
        history = json.loads((folder / "history.json").read_text())
        if cfg["provenance"] != expected["data"] or len(history) != 30 or history[-1]["epoch"] != 30:
            raise ValueError("Préentraînement incohérent ou incomplet.")
        checkpoint = torch.load(folder / "rotnet.pt", map_location="cpu", weights_only=True)
        features = torch.load(folder / "features.pt", map_location="cpu", weights_only=True)
        if not all(torch.equal(value, checkpoint["model_state_dict"]["features." + key])
                   for key, value in features.items()):
            raise ValueError("L’extracteur ne correspond pas au modèle final.")
    return data


def run(output, resume=False):
    initial = check_inputs()
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    if not output.is_dir():
        raise FileNotFoundError("Dossier de campagne absent.")
    # Une seule campagne active dans ce dossier, même après une interruption.
    with (output / ".lock").open("w") as lock:
        if os.name == "nt":
            lock.write("0")
            lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = output / "manifest.json"
        if resume:
            manifest = json.loads(manifest_path.read_text())
            if manifest["inputs"] != initial:
                raise ValueError("Sources, environnement ou données modifiés : choisir une nouvelle campagne.")
        else:
            manifest = {"inputs": initial, "epochs": 30, "state": "running",
                        "started_at": datetime.now(timezone.utc).isoformat(),
                        "tasks": [dict(job, state="pending") for job in tasks(output)]}
            (output / "logs").mkdir()
            save_json(output / "protocol.json", {
                "A": {"seed": 42, "labels": 40000, "epochs": 30, "batch_size": 128, "lr": 0.001},
                "B": {"seeds": SEEDS, "labels": 100, "epochs": 30, "batch_size": 20, "lr": 0.001},
                "RotNet": {"seeds": SEEDS, "labels": 0, "epochs": 30, "batch_size": 64, "lr": 0.001},
                "C": {"seeds": SEEDS, "labels": 100, "epochs": 30, "batch_size": 20, "lr_head": 0.001},
                "D": {"seeds": SEEDS, "labels": 100, "epochs": 30, "batch_size": 20,
                      "lr_head": 0.001, "lr_features": 0.0001},
                "selection": "dernière époque prévue ; pas de sélection ni réglage sur le test"})
        manifest.update(state="running", supervisor_pid=os.getpid())
        save_json(manifest_path, manifest)
        try:
            for i, job in enumerate(manifest["tasks"]):
                if job["state"] == "completed":
                    continue
                if check_inputs() != initial:
                    raise ValueError("Sources ou données modifiées pendant la campagne.")
                # Une tâche interrompue sans checkpoint reprenable est archivée, jamais effacée.
                folder = output / job["folder"]
                if job["state"] in ("running", "failed") and (job["kind"] != "RotNet" or not (folder / "rotnet.pt").is_file()):
                    if job["kind"] == "B":
                        candidates = list(folder.glob(f"B_seed{job['seed']}.*"))
                    else:
                        candidates = [folder] if folder.exists() else []
                    if candidates:
                        backup = output / "interrupted" / datetime.now().strftime("%Y%m%d_%H%M%S")
                        backup.mkdir(parents=True)
                        for candidate in candidates:
                            candidate.rename(backup / candidate.name)
                manifest["current_task"] = job["name"]
                job["state"] = "running"
                save_json(manifest_path, manifest)
                command = [sys.executable, "-u", "-m", "src.run_protocol", "--output-dir", str(output), "--task", str(i)]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1",
                           MPLBACKEND="Agg", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
                with (output / "logs" / f"{job['name']}.log").open("a") as log:
                    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                    manifest["worker_pid"] = process.pid
                    save_json(manifest_path, manifest)
                    code = process.wait()
                if code:
                    job["state"] = "failed"
                    raise RuntimeError(f"Échec de {job['name']} ; consulter son log.")
                job["state"] = "completed"
                save_json(manifest_path, manifest)
            if check_inputs() != initial:
                raise ValueError("Les données ont changé pendant la campagne.")
            data = validate_campaign(output, initial)
            from .compare import print_table, plot_accuracy, plot_confusion
            with (output / "comparison.txt").open("w") as file, redirect_stdout(file):
                print_table(data)
            plot_accuracy(data, output / "figures")
            plot_confusion(data, output_dir=output / "figures")
            manifest.update(state="completed", current_task=None, finished_at=datetime.now(timezone.utc).isoformat())
            save_json(output / "verification.json", {"state": "passed", "all_data_and_splits_match": True,
                      "same_environment": True, "final_checkpoints_only": True})
        except BaseException as error:
            manifest.update(state="failed", error=str(error))
            raise
        finally:
            save_json(manifest_path, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/nouvelle_campagne")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--task", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    os.chdir(ROOT)
    if args.check_only:
        print(json.dumps(check_inputs(), ensure_ascii=False, indent=2))
    elif args.task is not None:
        execute_task(tasks(output)[args.task], output)
    else:
        run(output, args.resume)
