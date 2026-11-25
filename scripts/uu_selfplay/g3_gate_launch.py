"""Run both training arms through the warm-up weight gate, then train only on the registered outcome.

    python g3_gate_launch.py PLAN.json LEDGER.jsonl

PLAN names the arms in their sequential order and, for each setting ('selected', then 'fallback') and arm, three
frozen commands (argv lists, run from the current directory):
    {"arms": ["selected", "clean"],
     "settings": {"selected": {"<arm>": {"warmup": [...], "gate": [...], "train": [...]}, ...},
                  "fallback": {...}}}
  warmup  the arm's critic-only warm-up from its initializer (warmup_stop.py); ends with its epoch-0 training state
          and exit 75;
  gate    weight_gate.py --arm <arm> --setting <setting> --out RESULT ... -- <trainer args> --resume <that state>;
          --arm/--setting/--out are read from weight_gate's own options, before the first '--' (the trainer's
          arguments after it carry their own --out);
  train   the arm's trainer resumed (--resume) from the same epoch-0 state as its gate, with a --save_dir that does
          not contain that state: the trainer keeps only its latest two training states, so training inside the
          warm-up's folder would delete the epoch-0 state the registration retains. A bound production monitor
          validates its journal on resume, so the training run's --monitor-out is the warm-up's.

This launcher must be the outermost wrapper. Put any resource guard (gpu_job.py), timeout or remrun around the
launcher process, never around a single step: gpu_job.py exits 75 when it never started its command, which this
launcher would read as a finished warm-up. A plan step that runs gpu_job.py is refused.

Before any step runs, the bound production monitor's fixed populations are checked against the data they must stay
apart from (check_monitor_populations): the 'train' population is a sample of the training manifest's rows; the
'reserve' population shares no POV or battle with the training manifest; neither touches the registered holdback
(the gate's --exclude manifest at the holdback digest its registration names); the two share nothing.

The rule (the registered decision rules of the weight gate):
  1. Every arm warms up, then every arm is gated, before any arm trains.
  2. Every arm passes at 'selected': every arm trains at 'selected'.
  3. Any arm fails at 'selected' (gate exit 3): no arm trains from those warm-ups. Every arm warms up again from its
     initializer with the 'fallback' commands and is re-gated at 'fallback'.
  4. Every arm passes at 'fallback': every arm trains at 'fallback'.
  5. Any arm fails at 'fallback': G3_WEIGHT_CONCENTRATION_HOLD. No arm trains; there is no third setting.
Anything other than those exits (a warm-up not ending in 75, a gate exit other than 0/3, a gate whose result file
disagrees with its exit) is an infrastructure failure, not a verdict: the launcher stops before any training and says
so. Training runs only from rule 2 or 4. Every step and the outcome are appended to LEDGER (which must not exist).
Exit status: 0 trained, 3 HOLD, 1 infrastructure or training failure.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SETTINGS = ('selected', 'fallback')
WARMUP_STOP = 75  # the warm-up's registered split-initial stop at epoch 0
FAILED_VERDICT = 3  # weight_gate.py's exit status for a written, failed verdict
HOLD = 'G3_WEIGHT_CONCENTRATION_HOLD'


class Infrastructure(Exception):
    """A step ended without a verdict; nothing after it may run."""


def option(argv, name, own=True):
    """The value of `name`, exactly once. own: only in the command's own options, before the first '--' (after it
    weight_gate passes the trainer's arguments, which have their own --out); otherwise anywhere in argv."""
    scope = argv[:argv.index('--')] if own and '--' in argv else argv
    found = [scope[i + 1] for i, a in enumerate(scope[:-1]) if a == name]
    if len(found) != 1:raise ValueError(f'Expected exactly one {name} in {scope}')
    return found[0]


def load_plan(path):
    """Refuse a plan that could train from the wrong state before anything runs."""
    plan = json.loads(Path(path).read_text())
    arms = plan['arms']
    if len(arms) != 2 or len(set(arms)) != 2:raise ValueError('The plan needs exactly two distinct arms')
    if set(plan['settings']) != set(SETTINGS):raise ValueError(f'The plan needs exactly the settings {SETTINGS}')
    outs = set()
    for setting in SETTINGS:
        if set(plan['settings'][setting]) != set(arms):raise ValueError(f'{setting}: commands for exactly the plan arms required')
        for arm in arms:
            steps = plan['settings'][setting][arm]
            if set(steps) != {'warmup', 'gate', 'train'}:raise ValueError(f'{setting}/{arm}: warmup, gate and train required')
            if '--resume' in steps['warmup']:raise ValueError(f'{setting}/{arm}: a warm-up starts from the initializer, not --resume')
            if '--resume' not in steps['train']:raise ValueError(f'{setting}/{arm}: training must --resume its gated warm-up state')
            if any(Path(a).name == 'gpu_job.py' for step in steps.values() for a in step):
                raise ValueError(f'{setting}/{arm}: a step runs gpu_job.py; guard the launcher as a whole, not a step')
            state = option(steps['train'], '--resume', own=False)
            if option(steps['gate'], '--resume', own=False) != state:
                raise ValueError(f'{setting}/{arm}: the gate and the training resume different states')
            if Path(state).is_relative_to(option(steps['train'], '--save_dir', own=False)):
                raise ValueError(f'{setting}/{arm}: training would write into the folder that holds its retained warm-up state')
            if any('--monitor-out' in steps[s] for s in ('warmup', 'train')) and (
                    option(steps['train'], '--monitor-out', own=False) != option(steps['warmup'], '--monitor-out', own=False)):
                raise ValueError(f'{setting}/{arm}: training must continue its warm-up\'s monitor journal')
            if option(steps['gate'], '--setting') != setting or option(steps['gate'], '--arm') != arm:
                raise ValueError(f'{setting}/{arm}: the gate command names a different setting or arm')
            outs.add(option(steps['gate'], '--out'))
    if len(outs) != 2 * len(arms):raise ValueError('Every gate needs its own --out')
    return plan


def _bound_json(path, expected, what):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:raise ValueError(f'{what} differs from its bound sha256: {path}')
    return json.loads(raw)


def _excludes(gate):
    own = gate[:gate.index('--')] if '--' in gate else gate
    return [(own[i + 1], own[i + 2]) for i, a in enumerate(own) if a == '--exclude']


def check_monitor_populations(plan, local=lambda path: path):
    """Refuse a bound monitor population that overlaps data it must stay apart from (see the module docstring).
    POVs are compared by payload sha256 and battles by tag. `local` maps a plan path to a readable file (identity on
    the training host). A step that binds no --monitor-config has no populations to check."""
    checked = {}
    for setting in SETTINGS:
        for arm in plan['arms']:
            steps = plan['settings'][setting][arm];train = steps['train']
            if '--monitor-config' not in train:continue
            config_path = option(train, '--monitor-config', own=False);manifest = option(train, '--data-manifest', own=False)
            key = (config_path, manifest, option(steps['gate'], '--amendment'))
            if key in checked:continue
            config = json.loads(Path(local(config_path)).read_bytes())
            kept = json.loads(Path(local(manifest)).read_bytes())['kept']
            training = ({r['sha256'] for r in kept}, {str(r['battle_tag']) for r in kept})
            amendment_path = local(option(steps['gate'], '--amendment'))
            amendment = _bound_json(amendment_path, option(steps['gate'], '--amendment-sha256'), 'Gate registration')
            prereg = _bound_json(Path(amendment_path).parent / amendment['amends'], amendment['amendsSha256'], 'Preregistration')
            digest = prereg['data']['holdbackManifestSha256']
            found = [path for path, sha in _excludes(steps['gate']) if sha == digest]
            if len(found) != 1:raise ValueError(f'{setting}/{arm}: the gate excludes the registered holdback {digest} not exactly once')
            holdback = _bound_json(local(found[0]), digest, 'Holdback manifest')
            held = ({r['sha256'] for r in holdback['inputs']}, {str(b['battleTag']) for b in holdback['battles']})
            if set(config['populations']) != {'train', 'reserve'}:raise ValueError('Monitor populations train and reserve required')
            rows = {}
            for name, bound in config['populations'].items():
                rows[name] = _bound_json(local(bound['manifest']), bound['manifestSha256'], f'Monitor {name} population')['povs']
            pairs = {name: ({r['sha256'] for r in r_}, {str(r['battleId']) for r in r_}) for name, r_ in rows.items()}
            problems = []
            if not (pairs['train'][0] <= training[0] and pairs['train'][1] <= training[1]):
                problems.append('the train population has POVs or battles outside the training manifest')
            if pairs['reserve'][0] & training[0] or pairs['reserve'][1] & training[1]:
                problems.append('the reserve population overlaps the training manifest')
            for name, (shas, tags) in pairs.items():
                if shas & held[0] or tags & held[1]:problems.append(f'the {name} population overlaps the holdback')
            if pairs['train'][0] & pairs['reserve'][0] or pairs['train'][1] & pairs['reserve'][1]:
                problems.append('the train and reserve populations overlap')
            if problems:raise ValueError(f'{setting}/{arm}: monitor populations refused: ' + '; '.join(problems))
            checked[key] = {name: dict(povs=len(r), battles=len(pairs[name][1])) for name, r in rows.items()}
    return checked


def main(argv=None):
    plan_path, ledger_path = (argv or sys.argv[1:])[:2]
    plan = load_plan(plan_path);ledger = Path(ledger_path)
    check_monitor_populations(plan)
    with ledger.open('x') as stream:
        def log(**event):
            stream.write(json.dumps(event) + '\n');stream.flush()
        def run(setting, arm, step):
            argv = plan['settings'][setting][arm][step]
            code = subprocess.run(argv).returncode
            log(event=step, setting=setting, arm=arm, exit=code)
            return code
        try:
            for setting in SETTINGS:
                for arm in plan['arms']:
                    if run(setting, arm, 'warmup') != WARMUP_STOP:raise Infrastructure(f'{arm} warm-up at {setting} did not stop at epoch 0')
                verdicts = {}
                for arm in plan['arms']:
                    code = run(setting, arm, 'gate')
                    if code not in (0, FAILED_VERDICT):raise Infrastructure(f'{arm} gate at {setting} exited {code} without a verdict')
                    out = Path(option(plan['settings'][setting][arm]['gate'], '--out'))
                    result = json.loads(out.read_text()) if out.is_file() else {}
                    if result.get('passed') is not (code == 0) or result.get('arm') != arm or result.get('setting') != setting:
                        raise Infrastructure(f'{arm} gate at {setting}: exit {code} disagrees with its result file')
                    verdicts[arm] = code == 0
                log(event='verdict', setting=setting, passed=verdicts)
                if all(verdicts.values()):
                    for arm in plan['arms']:
                        if run(setting, arm, 'train') != 0:
                            log(event='outcome', status='TRAINING_FAILED', setting=setting, arm=arm);return 1
                    log(event='outcome', status='TRAINED', setting=setting);return 0
            log(event='outcome', status=HOLD, actorUpdates=0);return 3
        except Infrastructure as e:
            log(event='outcome', status='INFRASTRUCTURE_FAILURE', reason=str(e), actorUpdates=0);return 1


if __name__ == '__main__':
    sys.exit(main())
