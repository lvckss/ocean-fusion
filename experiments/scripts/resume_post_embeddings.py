"""Resume the pending encoders under an external service manager.

Keep the original extractor byte-identical: its source hash is part of every
checkpoint. exec preserves this PID, which the MIL supervisor monitors.
"""

import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'data/features_v3/post_embeddings'


def main():
    os.chdir(ROOT)
    descriptor = os.open(OUTPUT / '.resume.lock', os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Another managed embedding extraction is active') from None
    os.set_inheritable(descriptor, True)
    old = OUTPUT / 'extraction.pid'
    if old.exists():
        try:
            previous = int(old.read_text().strip())
            command = Path(f'/proc/{previous}/cmdline').read_bytes()
            if b'bigfive.post_embeddings' in command or b'extract_post_embeddings' in command:
                raise SystemExit(f'Existing extractor is active: {previous}')
        except (OSError, ValueError):
            pass
    pending = []
    for model in ['luar', 'qwen3']:
        path = OUTPUT / model / 'manifest.json'
        manifest = json.loads(path.read_text()) if path.exists() else {}
        if not manifest.get('complete', False):
            pending.append(model)
    if not pending:
        print('Both pending encoders are already complete.', flush=True)
        return
    with tempfile.NamedTemporaryFile('w', dir=OUTPUT, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(str(os.getpid())+'\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, old)
    print(json.dumps({'event': 'managed_resume', 'pid': os.getpid(), 'pending_models': pending,
                      'completed_mpnet_encoders_untouched': True}), flush=True)
    os.execv(sys.executable, [sys.executable, '-u', '-m', 'bigfive.post_embeddings', '--models', *pending])


if __name__ == '__main__':
    main()
