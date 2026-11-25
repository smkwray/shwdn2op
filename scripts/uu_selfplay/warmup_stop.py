"""Critic-only warm-up segment of a generation training arm: its own generation_train run, stopped right after the
epoch-0 checkpoint.

    python warmup_stop.py RUN_DIR <generation_train.py arguments, without --resume>

The stop is the qualified split-initial stop of the native resume tests: generation_train.save_training_checkpoint
returns (the native training state is saved and its readiness file published), then the process exits 75 at epoch 0.
With --steps_per_epoch equal to --critic-warmup-updates, epoch 0 ends exactly when the critic-only warm-up does, so
the state on disk is the warmed critic the weight gate reads and the training run resumes. Nothing is pruned: epoch 0
is the first state written.

RUN_DIR (the arm's output folder for this setting) must not exist; it is created here, so a rerun never writes into
an earlier segment's folder. Any other ending exits with a status other than 75, which g3_gate_launch.py treats as an
infrastructure failure.
"""
import os
from pathlib import Path
import sys

WARMUP_STOP = 75  # g3_gate_launch.WARMUP_STOP


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run_dir, args = Path(argv[0]), argv[1:]
    if '--resume' in args:raise ValueError('A warm-up starts from its initializer, not --resume')
    run_dir.mkdir(parents=True, exist_ok=False)
    import generation_train
    original = generation_train.save_training_checkpoint
    def stop(e, save, identity, keep=2):
        original(e, save, identity, keep)
        if e.epoch == 0:
            sys.stdout.flush();sys.stderr.flush()
            os._exit(WARMUP_STOP)
    generation_train.save_training_checkpoint = stop
    sys.argv = ['generation_train', *args]
    generation_train.main()
    raise RuntimeError('The warm-up finished without reaching its epoch-0 checkpoint')


if __name__ == '__main__':
    main()
