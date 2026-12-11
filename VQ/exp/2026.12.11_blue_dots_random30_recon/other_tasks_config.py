from pathlib import Path
from runpy import run_path

base = Path(__file__).resolve().parents[1] / '2025.10.05_10vq_Zc[2]_Zs[0]_edim1_[0-20]_plus1024_1_tripleSet_Nothing_train0.3'
CONFIG = [dict(run_path(str(base / 'other_tasks_config.py'))['CONFIG'][0],
               num_sub_exp=1, initialization_seed=2026120800, cache_frozen_codes=True,
               optimal_checkpoint_finding_config={'keys': ['loss_ED'], 'iter_after': .1,
                                                  'record_name': 'Train_record.txt'})]
