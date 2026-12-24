"""Lance le Fog et les 3 Edge en une commande : python3 lancer.py  (Ctrl+C arrête tout)."""
import subprocess, sys, time

procs = [subprocess.Popen([sys.executable, "3_fog.py"])]
time.sleep(2)
procs += [subprocess.Popen([sys.executable, f"edge_zone{z}.py"]) for z in (1, 2, 3)]
try:
    for p in procs:
        p.wait()
except KeyboardInterrupt:
    for p in procs:
        p.terminate()
