from pathlib import Path
from runpy import run_path

base = Path(__file__).resolve().parents[1] / '2026.12.11_ablation_random30_main'
CONFIG = run_path(str(base / 'train_config.py'))["CONFIG"]
CONFIG.update(is_symm1=True, is_symm2=False, is_assoc=False)
