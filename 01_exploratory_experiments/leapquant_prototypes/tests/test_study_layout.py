"""Keep the historical archive separate from the current study."""
import ast
import importlib
import json
from pathlib import Path


def test_study_layout():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / 'archive/manifest.json').read_text())
    assert 'not standalone runnable' in manifest['policy']
    destinations = set()
    for entry in manifest['moves']:
        assert entry['destination'] == 'archive/legacy/' + entry['source']
        assert entry['destination'] not in destinations
        destinations.add(entry['destination'])
        assert (root / entry['destination']).stat().st_size == entry['bytes']
    assert destinations == {
        str(path.relative_to(root))
        for path in (root / 'archive/legacy').rglob('*') if path.is_file()
    }
    for module in ('leapquant.study', 'leapquant.core',
                   'benchmark_artifacts.qwen35_leapquant_tinybench.state_adapter',
                   'benchmark_artifacts.qwen35_leapquant_tinybench.compress_state'):
        assert importlib.import_module(module).__file__
    sources = list((root / 'leapquant').rglob('*.py'))
    sources += list((root / 'benchmark_artifacts').rglob('*.py'))
    for path in sources:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert all(alias.name.split('.')[0] != 'archive' for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or '').split('.')[0] != 'archive'
