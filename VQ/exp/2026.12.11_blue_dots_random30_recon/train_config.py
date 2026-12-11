from pathlib import Path
from runpy import run_path

base = Path(__file__).resolve().parents[1] / '2025.10.05_10vq_Zc[2]_Zs[0]_edim1_[0-20]_plus1024_1_tripleSet_Nothing_train0.3'
CONFIG = dict(run_path(str(base / 'train_config.py'))['CONFIG'],
              initialization_seed=2026120800, is_save_img=False, plus_by_embedding=False,
              plus_by_zcode=False, z_plus_loss_scalar=0., plus_recon_loss_scalar=0.,
              associative_z_loss_scalar=0., VQPlus_eqLoss_scalar=0.)

CONFIG['eval_config'] = {
    'pipeline_result_path': 'PIPELINE_EVAL',
    'matched_pairs': {'ratio': 0.3, 'seed': 20251005},
    'optimal_checkpoint_finding_config': {
        'record_name': 'Train_record.txt', 'keys': ['loss_ED'], 'iter_after': 0.1,
    },
}
