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
    resource.setrlimit(resource.RLIMIT_CPU, (10, 11))
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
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
    ns = {"__name__": "__main__"}
    try:
        exec(compile(data["program"], "<program>", "exec"), ns)
        exec(compile(data["tests"], "<tests>", "exec"), ns)
    except BaseException as exc:
        print(type(exc).__name__, file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
