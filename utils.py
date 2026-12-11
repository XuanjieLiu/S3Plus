from typing import List, Callable, Any
import torch
from torch.utils.data import ConcatDataset, DataLoader
from dataloader import SingleImgDataset
from dataloader_plus import MultiImgDataset
from VQ.common_func import make_dataset_trans



def make_dataset(data_path: str | List[str], dataset_cls: Callable[..., Any],
                     transform: Any = None, augment_times: int = 1) -> ConcatDataset:
    print(f"data_path is: {data_path}")
    path_list = data_path if isinstance(data_path, list) else [data_path]
    print(f"Making dataset from paths: {path_list}")
    # 如果有多个 set_path, 创建多个 dataset 并合并
    datasets = ConcatDataset([dataset_cls(path, augment_times=augment_times, transform=transform)
                              for path in path_list])
    return datasets


def split_train_holdout(dataset, train_ratio, seed=None):
    train_size = int(len(dataset) * train_ratio)
    lengths = [train_size, len(dataset) - train_size]
    if seed is None:
        return torch.utils.data.random_split(dataset, lengths)
    generator = torch.Generator().manual_seed(int(seed))
    return torch.utils.data.random_split(dataset, lengths, generator=generator)


def init_dataloaders(config):
    aug_t = config.get('augment_times', 1)
    blur_cfg = config.get('blur_config', None)
    is_blur = config.get('is_blur', False)
    use_eval_set = config.get('use_eval_set', True)
    trans = make_dataset_trans(is_blur, blur_cfg) if is_blur else None
    n_workers = config.get('num_workers', 0)
    loader_config = {
        'batch_size': config['batch_size'],
        'shuffle': True,
        'num_workers': n_workers,
        'persistent_workers': True if n_workers > 0 else False,
    }
    if config.get('is_random_split_data', False):
        print("Using random split data")
        train_ratio = config['train_data_ratio']
        dataset_all = make_dataset(config['train_data_path'], MultiImgDataset, transform=trans, augment_times=aug_t)
        train_dataset, eval_dataset = split_train_holdout(dataset_all, train_ratio, config.get('random_split_seed'))
        train_size, eval_size = len(train_dataset), len(eval_dataset)
        plus_train_loader = DataLoader(train_dataset, **loader_config)
        if use_eval_set and len(eval_dataset) > 0:
            plus_eval_loader = DataLoader(eval_dataset, **loader_config)
        else:
            plus_eval_loader = None
        print(f"Random split with ratio {train_ratio}, train size: {len(train_dataset)}, eval size: {len(eval_dataset)}")
    else:
        print("Using predefined datasets")
        plus_train_set = make_dataset(config['train_data_path'], MultiImgDataset, transform=trans, augment_times=aug_t)
        plus_train_loader = DataLoader(plus_train_set, **loader_config)
        plus_eval_loader = None
        if use_eval_set and config.get('plus_eval_set_path', None) is not None:
            plus_eval_set = make_dataset(config['plus_eval_set_path'], MultiImgDataset, transform=trans, augment_times=aug_t)
            if len(plus_eval_set) > 0:
                plus_eval_loader = DataLoader(plus_eval_set, **loader_config)
    if plus_eval_loader is None:
        print("No plus eval loader; evaluation on pair dataset will be skipped")
    if config.get('single_img_eval_set_path', None) is not None:
        single_img_eval_set = make_dataset(config['single_img_eval_set_path'], SingleImgDataset, transform=trans, augment_times=aug_t)
        single_img_eval_loader = DataLoader(single_img_eval_set, **loader_config)
    else:
        single_img_eval_loader = None
    return plus_train_loader, plus_eval_loader, single_img_eval_loader
