from pathlib import Path
import os
import subprocess
import sys
import time

BASE=Path(".build").resolve()
CUDA=BASE/"llama/llama-server.exe"
DIR=BASE/"alfworld"
stop_flag=Path(os.environ.get("REPLAYMEM_SERVER_STOP", DIR/"stop-servers.flag"))
log_dir=Path(os.environ.get("REPLAYMEM_SERVER_LOGS", DIR))
HOST=sys.argv[1] if len(sys.argv)>1 else "127.0.0.1"
tasks={}
for required in (CUDA, BASE/"qwen.gguf", DIR/"embedding.gguf"):
    if not required.is_file():
        raise SystemExit(f"Missing required file: {required}")
if stop_flag.exists():
    raise SystemExit("Remove .build/alfworld/stop-servers.flag before starting.")
try:
    while True:
        for name,model,port,options in [
            ("policy",BASE/"qwen.gguf",8001,["--jinja","-c","8192","-np","1","--alias","Qwen/Qwen3-4B-Instruct-2507"]),
            ("embed",DIR/"embedding.gguf",8002,["--embedding","--pooling","last","-c","4096","-b","4096","-ub","4096","-np","1","--alias","Qwen/Qwen3-Embedding-0.6B"]),
        ]:
            if name in tasks:
                continue
            stream=(log_dir/f"{name}.log").open("wb")
            cmd=[str(CUDA),"-m",str(model),"--host",HOST,"--port",str(port),"-ngl","99",
                 "--api-key","replaymem-local",*options]
            proc=subprocess.Popen(cmd,stdout=stream,stderr=stream,creationflags=subprocess.CREATE_NO_WINDOW)
            tasks[name]=(proc,stream)
            print(name,proc.pid,flush=True)
        for name,(proc,_) in tasks.items():
            if proc.poll() is not None:
                raise RuntimeError(f"{name} exited with {proc.returncode}")
        if stop_flag.exists():
            break
        time.sleep(3)
finally:
    for proc,stream in tasks.values():
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=15)
        stream.close()
