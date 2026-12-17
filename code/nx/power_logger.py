"""v3 · Orin NX power logger: reads the on-module INA3221 (sysfs, no sudo) at a fixed rate.

Rails (labels read from sysfs): in1 = VDD_IN (whole module input; the energy metric), in2 = VDD_CPU_GPU_CV,
in3 = VDD_SOC. Power = voltage (mV) × current (mA) / 1000 → mW. Timestamps are the NX's own clock
(time.time()), the same clock the policy server logs requests with, so energy can be attributed to
episodes without cross-machine clock sync.
Usage: power_logger.py --out file.csv [--hz 20]   (stop with SIGTERM/SIGINT)
"""
import argparse, glob, os, signal, time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--hz", type=float, default=20.0)
a = ap.parse_args()
H = glob.glob("/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*")[0]
labels = {i: open(f"{H}/in{i}_label").read().strip() for i in (1, 2, 3)}
files = {i: (open(f"{H}/in{i}_input"), open(f"{H}/curr{i}_input")) for i in (1, 2, 3)}
stop = {"x": False}
signal.signal(signal.SIGTERM, lambda *_: stop.update(x=True))
signal.signal(signal.SIGINT, lambda *_: stop.update(x=True))
mode = os.popen("nvpmodel -q 2>/dev/null | head -1").read().strip()
with open(a.out, "a") as f:
    f.write(f"# hwmon={H} labels={labels} hz={a.hz} power_mode={mode}\n")
    f.write("t," + ",".join(f"{labels[i]}_mW" for i in (1, 2, 3)) + "\n")
    period = 1.0 / a.hz
    nxt = time.time()
    while not stop["x"]:
        row = [time.time()]
        for i in (1, 2, 3):
            v, c = files[i]
            v.seek(0); c.seek(0)
            row.append(int(v.read()) * int(c.read()) / 1000.0)
        f.write(",".join(f"{x:.3f}" for x in row) + "\n")
        nxt += period
        time.sleep(max(0.0, nxt - time.time()))
