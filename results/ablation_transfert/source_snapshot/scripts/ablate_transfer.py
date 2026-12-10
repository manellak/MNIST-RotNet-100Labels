"""Ablation descriptive 2×2 : normalisation et point de transfert, trois graines.

30 époques, mêmes 100 labels ; aucun nouveau réglage choisi sur le test.
Depuis la racine : python -m scripts.ablate_transfer
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.data import load_labeled_subset
from src.engine import evaluate, train_one_epoch
from src.protocol import ROOT, SEEDS, file_hash, provenance
from src.transfer_cpu import make_model, write_json

VARIANTS = {
    "complet_brut": ("features64", False),
    "complet_normalise": ("features64", True),
    "convolutions_brutes": ("convolutions", False),
    "convolutions_normalisees": ("convolutions", True),
}


def run(source, output):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=False)
    source_hashes = {str(s): file_hash(source / f"rotnet/seed{s}/features.pt") for s in SEEDS}
    # Plan enregistré avant les entraînements et avant le chargement du test.
    write_json(output / "protocol.json", {
        "variants": VARIANTS, "seeds": SEEDS, "epochs": 30, "batch_size": 20,
        "learning_rate": .001, "mode": "frozen", "num_digit_labels": 100,
        "source_features_sha256": source_hashes,
        "code_sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in
                        [Path(__file__).resolve(), *sorted((ROOT / 'src').glob('*.py'))]},
        "purpose": "Analyse descriptive après les premiers tests ; aucun choix du meilleur modèle.",
        "limitation": "Le point de transfert change aussi la capacité de la tête ; ces deux effets restent liés.",
    })
    train = datasets.MNIST(ROOT / 'data', train=True, download=False, transform=transforms.ToTensor())
    test = DataLoader(datasets.MNIST(ROOT / 'data', train=False, download=False,
                                   transform=transforms.ToTensor()), batch_size=256)
    values = {name: [] for name in VARIANTS}
    for seed in SEEDS:
        subset, indices = load_labeled_subset(ROOT / f'splits/labels_seed{seed}.npz', train)
        images = torch.stack([subset[i][0] for i in range(len(subset))])
        features = source / f'rotnet/seed{seed}/features.pt'
        for name, (layer, normalized) in VARIANTS.items():
            model = make_model(layer, 'frozen', seed, features, images)
            if not normalized:
                model.feature_mean.zero_()
                model.feature_scale.fill_(1)
            before = {k: v.detach().clone() for k, v in model.state_dict().items()}
            optimizer = torch.optim.Adam(model.head_parameters(), lr=.001)
            loader = DataLoader(subset, batch_size=20, shuffle=True,
                                generator=torch.Generator().manual_seed(seed))
            history = [{'epoch': epoch, **train_one_epoch(model, loader, optimizer, 'cpu')}
                       for epoch in range(1, 31)]
            frozen = all(torch.equal(before[k], v) for k, v in model.state_dict().items()
                         if k.startswith('features.') and
                         (layer == 'features64' or k.split('.')[1] in ('0', '3')))
            assert frozen
            result = evaluate(model, test, 'cpu')
            folder = output / f'{name}_seed{seed}'
            folder.mkdir()
            config = {'variant': name, 'seed': seed, 'transfer_layer': layer,
                      'normalized': normalized, 'epochs': 30, 'num_digit_labels': 100,
                      'labeled_indices': indices.tolist(), 'provenance': provenance(seed),
                      'source_checkpoint_sha256': source_hashes[str(seed)]}
            torch.save({'model_state_dict': model.state_dict(), 'config': config}, folder / 'model.pt')
            write_json(folder / 'metrics.json', {
                'config': config, 'training_history': history, 'encoder_unchanged': frozen,
                'test_accuracy': result['accuracy'], 'test_correct': result['correct'],
                'test_total': result['total'], 'confusion_matrix': result['confusion_matrix'].tolist(),
            })
            values[name].append(result['accuracy'])
            print(f'{name} · {seed} : {result["accuracy"]:.2%}', flush=True)
    assert source_hashes == {str(s): file_hash(source / f'rotnet/seed{s}/features.pt') for s in SEEDS}
    write_json(output / 'summary.json', {
        name: {'scores': scores, 'mean': float(np.mean(scores)),
               'std': float(np.std(scores, ddof=1))} for name, scores in values.items()})
    write_json(output / 'verification.json', {'state': 'passed', 'experiments': 12,
        'same_100_labels': True, 'encoder_frozen': True, 'source_unchanged': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'results/nouvelle_campagne')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/ablation_transfert')
    args = parser.parse_args()
    run(args.source.resolve(), args.output_dir.resolve())
