"""Trusted image entrypoint. ALL candidate and reference execution stays here."""
import contextlib
import importlib.metadata
import json
import os
import resource
import sys


def main():
    if importlib.metadata.version('evalplus')!='0.3.1':raise RuntimeError('Wrong EvalPlus release')
    resource.setrlimit(resource.RLIMIT_FSIZE,(1048576,1048576))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    request=json.load(open('/input/request.json'))
    if request.get('preflight') is True:
        # Trusted capability test only: no benchmark/canonical/generated code.
        import multiprocessing
        import tempfile
        ready=os.geteuid()==65534 and bool(os.statvfs('/').f_flag & os.ST_RDONLY)
        with tempfile.TemporaryFile() as f:f.write(b'probe');f.flush()
        shared=multiprocessing.Value('i',7)
        if shared.value!=7 or not ready:raise RuntimeError('Sandbox capability probe failed')
        print(json.dumps(dict(status='ready',evalplus='0.3.1',uid=os.geteuid(),readonly=True,private_shm=True)))
        return
    problem=request['problem']
    if request.get('reference_only') is True:
        request['solution']=problem['prompt']+problem['canonical_solution']
    # Canonical expected-output computation AND cache loading are sandbox-only.
    from evalplus.data.mbpp import mbpp_deserialize_inputs
    for field in ('base_input','plus_input'):
        problem[field]=mbpp_deserialize_inputs(problem['task_id'],problem[field])
    with contextlib.redirect_stdout(sys.stderr):
        # Import only numerical harness modules, avoiding evaluate.py's codegen /
        # provider imports. These are the exact EvalPlus0.3.1 reference and test calls.
        from evalplus.gen.util import trusted_exec
        from evalplus.eval import untrusted_check,PASS,TIMEOUT
        from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
        result={}
        for name in ('base','plus'):
            inputs=problem[name+'_input']
            expected,times=trusted_exec(problem['prompt']+problem['canonical_solution'],inputs,
                problem['entry_point'],record_time=True,output_not_none=problem['entry_point'] in MBPP_OUTPUT_NOT_NONE_TASKS)
            result[name]=untrusted_check('mbpp',request['solution'],inputs,problem['entry_point'],
                expected=expected,atol=problem['atol'],ref_time=times,fast_check=False,min_time_limit=1,gt_time_limit_factor=4)
    base,plus=result['base'][0],result['plus'][0]
    ok=base==PASS and plus==PASS
    status='correct' if ok else 'timeout' if TIMEOUT in (base,plus) else 'incorrect'
    if status!='timeout' and not ok and any(not details for _,details in result.values()):status='execution_failure'
    print(json.dumps(dict(status=status,correct=ok,base=base,plus=plus,
        checked={k:len(v[1]) for k,v in result.items()},passed={k:sum(v[1]) for k,v in result.items()})))

if __name__=='__main__':main()
