"""Opaque Git provenance of the implementation actually imported; no content hashes."""
from pathlib import Path
import subprocess
import sys

SCOPES = ['leapquant', 'benchmark_artifacts/qwen35_leapquant_tinybench/state_adapter.py',
          'benchmark_artifacts/qwen35_leapquant_tinybench/compress_state.py', 'docs/evaluator', 'pyproject.toml', 'MANIFEST.in']


def identity(*,required=False,project_file=None):
    implementation=Path(project_file or __file__).resolve()
    root=implementation.parent
    def git(*args):
        return subprocess.check_output(['git','-C',str(root),*args],text=True,stderr=subprocess.DEVNULL,timeout=5).rstrip('\n')
    try:
        root=Path(git('rev-parse','--show-toplevel')).resolve()
        relative=str(implementation.relative_to(root))
        tracked=git('ls-files','--',relative).splitlines()
        if relative not in tracked:raise ValueError('Imported implementation is not tracked in its checkout')
        for module in list(sys.modules.values()):
            name=getattr(module,'__name__','');file=getattr(module,'__file__',None)
            if file and (name=='leapquant' or name.startswith('leapquant.') or name.startswith('benchmark_artifacts.qwen35_leapquant_tinybench.')):
                actual=Path(file).resolve()
                if not actual.is_relative_to(root):raise ValueError('Imported project modules span different checkouts')
                if not git('ls-files','--',str(actual.relative_to(root))):raise ValueError('Imported project module is untracked')
        status=git('status','--porcelain','--untracked-files=all','--',*SCOPES)
        # Local operator TOML/JSON/output files do not alter implementation identity.
        changes=[line for line in status.splitlines() if line[3:].endswith('.py')
                 or line[3:] in ('pyproject.toml','MANIFEST.in','leapquant/study/example.toml','docs/evaluator/Dockerfile')]
        result=dict(commit=git('rev-parse','HEAD'),clean=not bool(changes),verified_checkout=True)
    except (OSError,subprocess.SubprocessError,ValueError) as error:
        result=dict(commit=None,clean=False,verified_checkout=False,reason=str(error))
    if required and (not result['verified_checkout'] or not result['clean']):
        raise ValueError('Production execution requires a clean tracked editable implementation checkout')
    return result


def execution_identity(store,state):
    current=identity(required=True)
    previous=state.get('execution_source')
    if previous is not None and previous!=current:raise ValueError('Execution source revision/clean status changed on resume')
    if state.get('freeze') and previous is None:raise ValueError('Frozen run lacks execution source identity; reports remain available')
    state['execution_source']=current;store.save(state)
    return current
