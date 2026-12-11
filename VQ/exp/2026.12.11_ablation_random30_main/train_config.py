from pathlib import Path
from runpy import run_path

base = Path(__file__).resolve().parents[1] / '2026.12.11_blue_dots_random30_elpis'
CONFIG = run_path(str(base / 'train_config.py'))["CONFIG"]

# Expose the three switches actually read by PlusTrainer.associative_loss.
for legacy in ("is_symm_assoc", "is_pure_assoc", "is_assoc_on_e", "is_assoc_on_z"):
    CONFIG.pop(legacy, None)
CONFIG.update(is_full_symm=False, is_symm1=True, is_symm2=True, is_assoc=False,
              initialization_seed=2026121100, is_save_img=False, num_sub_exp=20)
CONFIG["eval_config"]["optimal_checkpoint_finding_config"] = {
    "keys": ["plus_recon", "plus_z", "loss_oper", "loss_ED"],
    "iter_after": 0.3, "record_name": "Train_record.txt",
}
