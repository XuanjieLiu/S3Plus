from pathlib import Path
from runpy import run_path

base = Path(__file__).resolve().parents[1] / '2025.05.19_10vq_Zc[2]_Zs[0]_edim1_[0-20]_plus1024_1_tripleSet_Nothing_trainAll'
CONFIG = run_path(str(base / 'train_config.py'))['CONFIG']

CONFIG['eval_config'] = {
    'pipeline_result_path': 'PIPELINE_EVAL',
    'matched_pairs': {'ratio': 0.3, 'seed': 20251005},
    'optimal_checkpoint_finding_config': {
        'record_name': 'Train_record.txt', 'keys': ['loss_ED'], 'iter_after': 0.1,
    },
}
