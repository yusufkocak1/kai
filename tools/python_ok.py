import platform
import struct
import sys
import sysconfig

problems = []
if not (3, 10) <= sys.version_info[:2] <= (3, 13):
    problems.append(f"surum {platform.python_version()} (3.10-3.13 gerekli)")
if struct.calcsize("P") != 8:
    problems.append("32-bit (64-bit gerekli)")
if platform.machine().lower() not in ("amd64", "x86_64", "arm64", "aarch64"):
    problems.append(f"islemci turu {platform.machine()}")
if sys.platform == "win32" and platform.machine().lower() == "arm64":
    problems.append("Windows ARM (PyTorch paketleri eksik)")
if sysconfig.get_config_var("Py_GIL_DISABLED"):
    problems.append("deneysel free-threaded surum")
if problems:
    print(f"  Uygun degil: {sys.executable}: " + ", ".join(problems))
sys.exit(1 if problems else 0)
