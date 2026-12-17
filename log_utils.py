"""Write console output to <prefix>-yy-mm-dd-hh-mm-ss.log at the same time.
Fully decoupled from business logic; it only takes effect when explicitly called."""
import sys
import os
import atexit
from contextlib import contextmanager
from datetime import datetime


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()
        return len(data)

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass

    def isatty(self):
        return False

    def fileno(self):
        for s in self.streams:
            try:
                return s.fileno()
            except Exception:
                continue
        raise OSError("no fileno available")


def redirect_output_to_log(prefix, log_dir='.'):
    """Start mirroring stdout/stderr into the log file. Returns (log_path, restore)."""
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime('%y-%m-%d-%H-%M-%S')
    log_path = os.path.join(log_dir, f'{prefix}-{ts}.log')

    log_file = open(log_path, 'a', encoding='utf-8', buffering=1)

    orig_stdout = sys.__stdout__
    orig_stderr = sys.__stderr__

    sys.stdout = Tee(orig_stdout, log_file)
    sys.stderr = Tee(orig_stderr, log_file)

    restored = {'done': False}

    def restore():
        if restored['done']:
            return
        restored['done'] = True
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        try:
            log_file.close()
        except Exception:
            pass

    # Fallback for abnormal/normal process exit
    atexit.register(restore)
    return log_path, restore


@contextmanager
def log_output(prefix, log_dir='.'):
    """'with' statement version; restores automatically when the block exits."""
    path, restore = redirect_output_to_log(prefix, log_dir)
    try:
        yield path
    finally:
        restore()