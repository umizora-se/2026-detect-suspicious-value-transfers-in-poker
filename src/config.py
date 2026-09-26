from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
WORK = ROOT / "work"
WORK.mkdir(exist_ok=True)

MIN_SHARED = 38          # evaluation pairs all have >= 38 shared hands
FAMILIES = ["coordinated_isolation", "directed_transfer", "soft_play"]
N_JOBS = 8               # LightGBM threads (box is shared with other jobs)
SEED = 42
