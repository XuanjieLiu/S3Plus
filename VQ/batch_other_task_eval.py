import argparse
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import torch
from other_task_eval import OtherTask, is_need_train
from common_func import EXP_ROOT, find_optimal_checkpoint_num_by_train_config, load_config_from_exp_name


def train_heads(name, run):
    base = load_config_from_exp_name(name)
    tasks = load_config_from_exp_name(name, config_name='other_tasks_config')
    directory = Path(EXP_ROOT) / name / str(run)
    for config in tasks:
        number = find_optimal_checkpoint_num_by_train_config(str(directory), base, config.get('optimal_checkpoint_finding_config'))
        checkpoint = directory / f'checkpoint_{number}.pt'
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        task = OtherTask(base, dict(config, pretrained_path=str(checkpoint)))
        for head in range(1, config.get('num_sub_exp', 20) + 1):
            out = directory / str(head)
            out.mkdir(exist_ok=True)
            os.chdir(out)
            if is_need_train(config):
                if 'initialization_seed' in config:
                    torch.manual_seed(config['initialization_seed'] + run + (head-1)*base.get('num_sub_exp', 20))
                task.train()
        task.delete_loader_iter()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('experiments', nargs='+')
    parser.add_argument('--run', type=int)
    args = parser.parse_args()
    torch.multiprocessing.set_start_method('spawn', force=True)
    for name in args.experiments:
        count = load_config_from_exp_name(name).get('num_sub_exp', 20)
        if args.run is not None and not 1 <= args.run <= count:
            parser.error(f'Run must be in 1..{count}')
        for run in ([args.run] if args.run is not None else range(1, count + 1)):
            train_heads(name, run)
