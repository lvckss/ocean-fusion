"""Detach the supervisor from the invoking terminal/process using a double fork."""

import argparse
import os
from pathlib import Path
import hashlib
import shutil
import subprocess
import sys
import time

from experiments.semantic_mil.run import DEFAULT_OUTPUT,ROOT,alive,initialize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args();output=args.output.resolve();initialize(output)
    pidfile=output / 'supervisor.pid'
    if pidfile.exists() and alive(int(pidfile.read_text().strip())):
        raise SystemExit(f'Supervisor already active: {pidfile.read_text().strip()}')
    # Prefer the OS user service manager: restart on failure and lifetime
    # independent of Codex, its tool server and the invoking terminal.
    if shutil.which('systemd-run') and subprocess.run(
            ['systemctl','--user','is-system-running'],capture_output=True).returncode in (0,1):
        unit='teclin-semantic-mil-'+hashlib.sha256(str(output).encode()).hexdigest()[:8]
        command=['systemd-run','--user','--unit='+unit,
                 '--property=WorkingDirectory='+str(ROOT),
                 '--property=Restart=on-failure','--property=RestartSec=30',
                 '--property=MemoryMax=16G','--property=MemorySwapMax=0',
                 '--property=KillMode=control-group',
                 '--property=StandardOutput=append:'+str(output / 'daemon.log'),
                 '--property=StandardError=append:'+str(output / 'daemon.log'),
                 '--setenv=PYTHONHASHSEED=20261125','--setenv=CUBLAS_WORKSPACE_CONFIG=:4096:8',
                 '--setenv=CUDA_VISIBLE_DEVICES=0',
                 '--setenv=OMP_NUM_THREADS=4','--setenv=MKL_NUM_THREADS=4','--setenv=OPENBLAS_NUM_THREADS=4',
                 '--setenv=HF_HUB_OFFLINE=1','--setenv=TRANSFORMERS_OFFLINE=1',
                 sys.executable,'-u','-m','experiments.semantic_mil.run','--output',str(output)]
        subprocess.run(command,check=True)
        (output / 'systemd_unit.txt').write_text(unit+'\n')
        for _ in range(100):
            query=subprocess.run(['systemctl','--user','show',unit,'--property=MainPID','--value'],capture_output=True,text=True,check=True)
            pid=int(query.stdout.strip() or '0')
            if pid>0 and alive(pid):
                pidfile.write_text(str(pid)+'\n')
                print(f'SUPERVISOR_PID={pid}\nSYSTEMD_UNIT={unit}\nOUTPUT={output}',flush=True)
                return
            time.sleep(.1)
        raise RuntimeError('systemd did not start a live supervisor')
    first=os.fork()
    if first:
        os.waitpid(first,0)
        for _ in range(100):
            if pidfile.exists():
                pid=int(pidfile.read_text().strip())
                if alive(pid):print(f'SUPERVISOR_PID={pid}\nOUTPUT={output}',flush=True);return
            time.sleep(.1)
        raise RuntimeError('Detached supervisor failed to start')
    os.setsid()
    second=os.fork()
    if second:os._exit(0)
    os.chdir(ROOT);os.umask(0o077)
    log=os.open(output / 'daemon.log',os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
    null=os.open(os.devnull,os.O_RDONLY)
    os.dup2(null,0);os.dup2(log,1);os.dup2(log,2)
    os.close(null);os.close(log)
    pidfile.write_text(str(os.getpid())+'\n')
    environment=dict(os.environ)
    environment.update(PYTHONHASHSEED='20261125',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                       OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
                       HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    os.execve(sys.executable,[sys.executable,'-u','-m','experiments.semantic_mil.run','--output',str(output)],environment)


if __name__=='__main__':main()
