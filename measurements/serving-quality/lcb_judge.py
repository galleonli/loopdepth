"""Run a single benchmark test in a timed, unprivileged child on the GPU host."""
import ctypes
import errno
import json
import os
from pathlib import Path
import resource
import sys

def main():
    if os.geteuid() != 0 or not (Path(os.environ["JUDGE_ROOT"])/".ready").is_file():
        raise RuntimeError("Use the isolated judge on the rented Linux host")
    import importlib.util
    path = str(Path(os.environ["BENCHMARK_DATA"])/"testing_util.py")
    spec = importlib.util.spec_from_file_location("official_lcb", path)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    data = json.load(sys.stdin)
    sec = ctypes.CDLL("libseccomp.so.2")
    sec.seccomp_init.argtypes = [ctypes.c_uint32]
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    sec.seccomp_load.argtypes = [ctypes.c_void_p]
    sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    os.chroot(os.environ["JUDGE_ROOT"])
    os.chdir("/")
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    resource.setrlimit(resource.RLIMIT_CPU, (110, 115))
    resource.setrlimit(resource.RLIMIT_AS, (3*1024**3, 3*1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    filt = sec.seccomp_init(0x7fff0000)
    assert filt
    for name in ("socket", "socketpair", "connect", "bind", "listen", "accept", "accept4",
                 "clone", "clone3", "fork", "vfork", "execve", "execveat", "ptrace",
                 "kill", "tkill", "tgkill", "process_vm_writev", "io_uring_setup"):
        nr = sec.seccomp_syscall_resolve_name(name.encode())
        if nr >= 0:
            assert sec.seccomp_rule_add(filt, 0x50000 | errno.EPERM, nr, 0) == 0
    assert sec.seccomp_load(filt) == 0
    try:
        scores, meta = official.run_test({"input_output": json.dumps(data["payload"])},
                                         test=data["program"], timeout=6)
        if len(scores)==len(data["payload"]["inputs"]) and all(v is True for v in scores):
            return 0
        print(str(meta.get("error_message", "") or meta.get("error","failed"))[:200], file=sys.stderr)
    except BaseException as exc:
        print(type(exc).__name__, str(exc)[:120], file=sys.stderr)
    return 1

if __name__ == "__main__":
    sys.exit(main())
