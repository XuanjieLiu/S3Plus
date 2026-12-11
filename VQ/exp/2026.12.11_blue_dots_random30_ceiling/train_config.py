from pathlib import Path
from runpy import run_path

base = Path(__file__).resolve().parents[1] / '2025.05.19_10vq_Zc[2]_Zs[0]_edim1_[0-20]_plus1024_1_tripleSet_Nothing_trainAll'
CONFIG = run_path(str(base / 'train_config.py'))['CONFIG']
