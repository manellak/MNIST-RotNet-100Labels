"""Vérifie les résultats, génère les figures et compile les livrables sans entraînement.

Depuis la racine : python -m scripts.build_report
XeLaTeX doit être installé ; --reuse-assets compile les figures déjà présentes.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'docs/rapport'
OUTPUT = ROOT / 'output/pdf'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(reuse_assets=False):
    executable = shutil.which('xelatex')
    if executable is None:
        raise RuntimeError('Installer XeLaTeX avant de compiler le rapport.')
    if not reuse_assets:
        for module in ('scripts.verify_results', 'scripts.build_report_assets'):
            subprocess.run([sys.executable, '-m', module], cwd=ROOT, check=True)
    sources = json.loads((REPORT / 'generated/source_sha256.json').read_text())
    for name, expected in sources.items():
        if digest(ROOT / name) != expected or digest(REPORT / 'code' / name) != expected:
            raise ValueError(f'Source d’annexe périmée : {name}. Régénérer les figures et copies.')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Les auxiliaires restent dans un dossier temporaire, hors des sources du rapport.
    with tempfile.TemporaryDirectory(prefix='mnist-report-') as temporary:
        for _ in range(2):
            result = subprocess.run([
                executable, '-interaction=nonstopmode', '-halt-on-error',
                '-no-shell-escape', f'-output-directory={temporary}', 'rapport.tex',
            ], cwd=REPORT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError('Compilation LaTeX interrompue :\n' + '\n'.join(result.stdout.splitlines()[-25:]))
        if 'undefined on input line' in result.stdout or 'There were undefined references' in result.stdout:
            raise ValueError('Des références LaTeX restent non résolues.')
        shutil.copyfile(Path(temporary) / 'rapport.pdf', OUTPUT / 'rapport_mnist_rotnet.pdf')
    archive = OUTPUT / 'sources_rapport_mnist_rotnet.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as zipped:
        for path in sorted(REPORT.rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts:
                continue
            relative = path.relative_to(REPORT)
            if relative.as_posix() in ('rapport.tex', 'README.md') or relative.parts[0] in ('assets', 'generated', 'code'):
                zipped.write(path, Path('rapport_mnist_rotnet') / relative)
    with zipfile.ZipFile(archive) as zipped:
        if zipped.testzip() is not None:
            raise ValueError('Archive LaTeX endommagée.')
    files = [OUTPUT / 'rapport_mnist_rotnet.pdf', archive]
    (OUTPUT / 'livrables_sha256.json').write_text(json.dumps({
        p.name: {'sha256': digest(p), 'bytes': p.stat().st_size} for p in files
    }, indent=2) + '\n')
    for path in files:
        print('Livrable :', path.relative_to(ROOT))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-assets', action='store_true',
                        help='Utiliser les figures existantes et vérifier les copies de code, sans régénération.')
    build(parser.parse_args().reuse_assets)
