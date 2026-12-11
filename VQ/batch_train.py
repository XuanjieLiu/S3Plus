import argparse
import os
import random
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from common_func import EXP_ROOT, load_config_from_exp_name
from train import is_need_train, PlusTrainer


def train_experiment(name, selected_run):
    base = load_config_from_exp_name(name)
    count = base.get('num_sub_exp', 20)
    if selected_run is not None and not 1 <= selected_run <= count:
        raise ValueError(f"Run must be between 1 and {count}")
    for run in ([selected_run] if selected_run is not None else range(1, count + 1)):
        config = base.copy()
        if base.get('random_split_seed') is not None:
            config['random_split_seed'] = base['random_split_seed'] + run
        if base.get('initialization_seed') is not None:
            seed = base['initialization_seed'] + run
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
        directory = Path(EXP_ROOT) / name / str(run)
        directory.mkdir(exist_ok=True)
        os.chdir(directory)
        print(f'Training {name}, run {run}, split seed {config.get("random_split_seed")}')
        if is_need_train(config):
            PlusTrainer(config).train()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('experiments', nargs='+')
    parser.add_argument('--run', type=int, help='Train a single run (numbered from 1)')
    args = parser.parse_args()
    for experiment in args.experiments:
        train_experiment(experiment, args.run)
