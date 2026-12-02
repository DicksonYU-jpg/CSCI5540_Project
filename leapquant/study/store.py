"""Single-writer durable records, bounded attempts, cumulative active-work budget."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import time
import uuid


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.pending')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


class BudgetStop(RuntimeError): pass


class Store:
    def __init__(self, root, *, clock=time.time):
        self.root=Path(root).resolve(); self.clock=clock

    @contextmanager
    def writer(self):
        self.root.mkdir(parents=True,exist_ok=True)
        with (self.root/'writer.lock').open('a') as f:
            try: fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: raise RuntimeError('Another writer holds this study')
            def terminated(*_):raise InterruptedError('Host SIGTERM; attempt unwinding and cleanup')
            previous=signal.signal(signal.SIGTERM,terminated)
            try: yield self
            finally:
                signal.signal(signal.SIGTERM,previous)
                fcntl.flock(f,fcntl.LOCK_UN)

    def path(self,key):
        if not key or any(p in ('..','') for p in key.split('/')) or key.startswith('/'):
            raise ValueError('Invalid record key')
        return self.root/'records'/f'{key}.json'

    def has(self,key): return self.path(key).is_file()
    def get(self,key): return read(self.path(key))
    def put(self,key,value):
        path=self.path(key)
        if path.exists():
            if read(path)!=value: raise ValueError(f'Immutable record conflict: {key}')
            return
        atomic(path,value)

    def state(self):
        p=self.root/'state.json'
        return read(p) if p.exists() else {}

    def save(self,state): atomic(self.root/'state.json',state)

    def journal(self,event):
        event=dict(event,utc=datetime.fromtimestamp(self.clock(),timezone.utc).isoformat())
        path=self.root/'attempts.jsonl'
        # A crash can tear ONLY the final append. Repair that tail under the writer
        # lock before appending, so later durable events never follow invalid JSON.
        if path.exists():
            with path.open('r+b') as f:
                content=f.read()
                if content and not content.endswith(b'\n'):
                    end=content.rfind(b'\n')+1
                    try:json.loads(content[end:])
                    except json.JSONDecodeError:f.truncate(end)
                    else:f.seek(0,os.SEEK_END);f.write(b'\n')
                    f.flush();os.fsync(f.fileno())
        with path.open('a') as f:
            f.write(json.dumps(event,sort_keys=True,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())

    def events(self):
        p=self.root/'attempts.jsonl'
        if not p.exists():return []
        events=[]
        lines=p.read_text().splitlines()
        for i,line in enumerate(lines):
            try: events.append(json.loads(line))
            except json.JSONDecodeError:
                if i != len(lines)-1:raise
                # Only a torn final append may be discarded; starts already fsynced.
        return events

    def spending(self):
        events=self.events()
        starts={e['attempt']:e for e in events if e['event']=='start'}
        ends={e['attempt']:e for e in events if e['event']=='end'}
        measured=sum(e['seconds'] for e in ends.values())
        conservative=sum(e['reservation'] for k,e in starts.items() if k not in ends)
        return dict(measured_seconds=measured,unclosed_conservative_seconds=conservative,
                    charged_seconds=measured+conservative,
                    unclosed_attempts=[k for k in starts if k not in ends])

    def remaining(self,config):
        cumulative=config.available_hours*3600-self.spending()['charged_seconds']
        deadline=datetime.fromisoformat(config.deadline).timestamp()-self.clock()
        return max(0,min(cumulative,deadline))

    def admission(self,state=None):
        """Current budget view of the saved preparation forecast; no external work."""
        state=self.state() if state is None else state
        saved=state.get('admission')
        if not saved:return None
        if 'required_seconds' not in saved:
            # Historical forecasts carry no explicit approval or current fit proof.
            return dict(support='legacy-read-only',saved=saved,current={})
        budget=state['budget'];spending=self.spending()
        cumulative=max(0,budget['available_hours']*3600-spending['charged_seconds'])
        deadline=max(0,datetime.fromisoformat(budget['deadline']).timestamp()-self.clock())
        remaining=min(cumulative,deadline)
        requirements=saved['required_seconds']
        fits={tier:requirements[tier]<=remaining for tier in ('full','half')}
        recommendation=next((tier for tier in ('full','half') if fits[tier]),None)
        return dict(saved,current=dict(utc=self.utc(),budget=budget,spending=spending,
            cumulative_remaining_seconds=cumulative,deadline_remaining_seconds=deadline,
            remaining_seconds=remaining,fits=fits,recommendation=recommendation),
            selected_tier=state.get('tier'),pending_decision=state.get('decision_pending',False))

    def utc(self):
        return datetime.fromtimestamp(self.clock(),timezone.utc).isoformat()

    def configure(self,config,extend=False):
        state=self.state()
        if state:
            if state['scientific'] != config.scientific():raise ValueError('Scientific configuration changed on resume')
            old=state['budget']
            new=dict(available_hours=config.available_hours,deadline=config.deadline)
            if old!=new:
                if not extend or new['available_hours']<old['available_hours'] or datetime.fromisoformat(new['deadline'])<datetime.fromisoformat(old['deadline']):
                    raise ValueError('Budget change requires explicit --extend-budget and cannot reduce limits')
                state['budget']=new
                state.setdefault('extensions',[]).append(dict(previous=old,current=new))
                self.save(state)
        else:
            state=dict(schema=1,scientific=config.scientific(),budget=dict(available_hours=config.available_hours,deadline=config.deadline),
                       status='incomplete',resolved={},tier=None,freeze=False)
            self.save(state)
        return state

    @contextmanager
    def attempt(self,key,config,seconds=None,reserve=True,*,admit=True):
        reservation=min(config.task_seconds,seconds or config.task_seconds)
        available=self.remaining(config)-(config.reserve_hours*3600 if reserve else 0)
        if admit and reservation>available:raise BudgetStop(f'{key}: needs {reservation:.1f}s; available {available:.1f}s after reserve')
        attempt=uuid.uuid4().hex
        self.journal(dict(event='start',attempt=attempt,key=key,reservation=reservation))
        started=self.clock();monotonic_started=time.monotonic()
        def elapsed():return max(0,time.monotonic()-monotonic_started if self.clock is time.time else self.clock()-started)
        old_handler=None
        def expired(*_): raise BudgetStop(f'{key}: bounded attempt expired')
        try:
            if self.clock is time.time:
                old_handler=signal.signal(signal.SIGALRM,expired)
                signal.setitimer(signal.ITIMER_REAL,reservation)
            yield started+reservation
        except BaseException as e:
            self.journal(dict(event='end',attempt=attempt,key=key,seconds=elapsed(),outcome=type(e).__name__))
            raise
        else:
            self.journal(dict(event='end',attempt=attempt,key=key,seconds=elapsed(),outcome='ok'))
        finally:
            if old_handler is not None:
                signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old_handler)


def choose_tier(estimates,remaining,safety=1.2,reserve=12*3600):
    for tier in ('full','half'):
        if estimates[tier]*safety+reserve <= remaining:return tier
    return None
