"""Trusted container PID1. Never imports EvalPlus or executes request code itself.

Linux namespace PID1 cannot be stopped/killed by namespace children. No handler
can disable the monotonic deadline. Exiting PID1 destroys all container processes,
including workers which create new sessions. Host subprocess tests cover only
known-benign children and process groups; Docker isolation needs operator testing.
"""
import os
import signal
import subprocess
import sys
import time

MAX_WALL_SECONDS = 7200


def protect_supervisor():
    import ctypes
    libc=ctypes.CDLL(None,use_errno=True)
    # Deny same-UID ptrace/process_vm_writev and reap adopted worker descendants.
    for option,value in ((4,0),(36,1)):  # PR_SET_DUMPABLE, PR_SET_CHILD_SUBREAPER
        if libc.prctl(option,value,0,0,0)!=0:raise OSError(ctypes.get_errno(),'supervisor prctl')


def supervise(argv,seconds):
    if type(seconds) not in (int,float) or not 0<seconds<=MAX_WALL_SECONDS:
        raise ValueError('Invalid bounded supervisor deadline')
    deadline=time.monotonic()+seconds
    child=subprocess.Popen(argv,start_new_session=True)
    try:
        while child.poll() is None:
            remaining=deadline-time.monotonic()
            if remaining<=0:
                if os.getpid()==1:os._exit(124)  # Namespace teardown, without waiting on child code.
                return 124
            time.sleep(min(.05,remaining))
        return child.returncode
    finally:
        # Kill group even if the direct child exited with surviving children.
        try:os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        child.wait()
        reap_deadline=time.monotonic()+.5
        while time.monotonic()<reap_deadline:
            try:pid,_=os.waitpid(-1,os.WNOHANG)
            except ChildProcessError:break
            if pid==0:time.sleep(.01)


def main():
    # Read only operator-supplied environment, before any untrusted child exists.
    if os.getpid()!=1:raise RuntimeError('Trusted evaluator supervisor must be container PID1')
    protect_supervisor()
    seconds=int(os.environ['STUDY_WALL_SECONDS'])
    status=supervise([sys.executable,'-I','/opt/study/evaluator.py'],seconds)
    return status


if __name__=='__main__':raise SystemExit(main())
