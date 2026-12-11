from pathlib import Path
from runpy import run_path

base = Path(__file__).resolve().parents[1] / '2026.12.11_blue_dots_random30_elpis'
CONFIG = run_path(str(base / 'other_tasks_config.py'))["CONFIG"]

training = run_path(str(Path(__file__).with_name("train_config.py")))["CONFIG"]
CONFIG[0].update(initialization_seed=2026121100, num_sub_exp=1,
                 optimal_checkpoint_finding_config=training["eval_config"]["optimal_checkpoint_finding_config"])
