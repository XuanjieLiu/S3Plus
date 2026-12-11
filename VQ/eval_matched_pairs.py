"""Matched random addend splits for deterministic number prototypes."""
import csv
import hashlib
import json
import pickle
from pathlib import Path

import torch
from common_func import (DEFAULT_KEYS, ITER_AFTER, find_optimal_checkpoint_num,
                         find_optimal_checkpoint_num_by_train_config)
from VQVAE import VQVAE
from dataloader import SingleImgDataset
from dataloader_plus import MultiImgDataset
from other_task_eval import OtherTask
from shared import DEVICE
from simple_FC import SimpleFC
from two_dim_num_vis import nearest_neighbor_analysis
from utils import split_train_holdout


def integer_codes(model, path):
    data = SingleImgDataset(path)
    items = []
    for i in range(len(data)):
        image, label = data[i]
        items.append((int(label.split('-')[0]), image))
    items.sort(key=lambda item: item[0])
    labels, images = zip(*items)
    if tuple(range(len(labels))) != labels:
        raise ValueError('Expected one prototype for each consecutive nonnegative integer')
    return model.batch_encode_to_z(torch.stack(images).to(DEVICE))[0]


def midpoint_pairs(integer_pairs, max_label):
    # Store doubled operands as integers, so shared midpoints deduplicate exactly.
    return sorted({(2*a + d, 2*b - d) for a, b in integer_pairs for d in (-1, 1)
                   if 0 < 2*a + d < 2*max_label and 0 < 2*b - d < 2*max_label})


def score(model, codes, pairs, midpoints=False):
    if not pairs:
        return []
    a, b = torch.tensor(pairs, device=DEVICE).T
    if midpoints:
        bank = (codes[:-1] + codes[1:]) / 2
        x, y, target = bank[a//2], bank[b//2], codes[(a+b)//2]
    else:
        x, y, target = codes[a], codes[b], codes[a+b]
    output = model.plus(x, y)[0]
    pred_ids = model.find_indices(output, False).flatten().long().tolist()
    target_ids = model.find_indices(target, False).flatten().long().tolist()
    return [[a, b, p, t] for (a, b), p, t in zip(pairs, pred_ids, target_ids)]


def readout(config, spec, ckpt):
    task = OtherTask(config, dict(spec, pretrained_path=str(ckpt)))
    head_file = ckpt.parent / '1' / task.fc_model_path
    last = (head_file.parent / task.eval_result_path).read_text().splitlines()[-1]
    epoch = int(last.split('-', 1)[0])
    if epoch != spec['max_iter_num'] - 1:
        raise ValueError(f'Incomplete head training at {head_file}, epoch {epoch}')
    task.simple_fc = SimpleFC(spec['fc_network_config'], task.latent_code_1 * 2, task.num_class).to(DEVICE)
    task.simple_fc.load_state_dict(torch.load(head_file, map_location=DEVICE, weights_only=True))
    task.simple_fc.eval()
    task.pretrained.eval()
    correct = count = 0
    for sample in task.eval_loader:
        logits, target, *_ = task.fc_comp(sample)
        correct += int((logits.argmax(1) == target).sum())
        count += target.numel()
    logged = float(last.split('accu:', 1)[1].split(',', 1)[0])
    if abs(correct/count - logged) > 1e-6:
        raise ValueError(f'Saved head and its final record disagree: {head_file}')
    return task.pretrained, {'subtraction_correct': correct, 'subtraction_total': count,
                             'head_epoch': epoch, 'head_sha256': hashlib.sha256(head_file.read_bytes()).hexdigest()}


def matched_split(config, ratio, seed):
    # MultiImgDataset.f_list has the same ordering used by the training loader.
    data = MultiImgDataset(config['train_data_path'], cache_all=False)
    pairs = [tuple(map(int, name.split('-')[:2])) for name in data.f_list]
    if len(set(pairs)) != len(pairs):
        raise ValueError('Matched pair evaluation requires one image triplet per ordered pair')
    observed, heldout = split_train_holdout(pairs, ratio, seed)
    return sorted(observed), sorted(heldout)


def evaluate_run(config, run, ckpt, spec):
    probes = config['eval_config']['matched_pairs']
    seed = probes['seed'] + run
    observed, heldout = matched_split(config, probes['ratio'], seed)
    model, subtraction = readout(config, spec, ckpt)
    codes = integer_codes(model, config['single_img_eval_set_path'])
    if set(observed + heldout) != {(m, n) for m in range(len(codes)) for n in range(len(codes)-m)}:
        raise ValueError('The reference dataset must contain the complete ordered addition table')
    add = score(model, codes, heldout)
    interp = score(model, codes, midpoint_pairs(observed, len(codes)-1), midpoints=True)
    interp_holdout = score(model, codes, midpoint_pairs(heldout, len(codes)-1), midpoints=True)
    ids = model.find_indices(codes, False).flatten().long().tolist()
    return dict(run=run, split_seed=seed, observed=observed, heldout=heldout, checkpoint=ckpt.name,
                checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(), **subtraction,
                predictions_addition=add, predictions_interpolation_train_neighbors=interp,
                predictions_interpolation_heldout_neighbors=interp_holdout, integer_code_ids=ids,
                integer_embeddings=codes.tolist(), codebook=model.vq_layer.embeddings.weight.tolist(),
                heldout_hard=sum(p == t for _, _, p, t in add)/len(add),
                interpolation_train_neighbors_hard=sum(p == t for _, _, p, t in interp)/len(interp),
                orderliness=float(nearest_neighbor_analysis(codes.cpu().numpy(), list(range(len(codes))))))

def addition_sweep(config, experiment, checkpoint_index):
    """Score every held-out ordered pair in the original seeded training split."""
    if not config.get('is_random_split_data') or config.get('augment_times', 1) != 1:
        raise ValueError('Expected random splits of canonical, unaugmented triplets')
    overrides = {}
    if checkpoint_index is not None:
        with checkpoint_index.open() as f:
            for row in csv.DictReader(f):
                if row['experiment'] == experiment.name:
                    run = int(row['run'])
                    if run in overrides:
                        raise ValueError(f'Duplicate checkpoint for {experiment.name} run {run}')
                    overrides[run] = row

    results = []
    for run in range(1, config.get('num_sub_exp', 20) + 1):
        directory = experiment / str(run)
        if run in overrides:
            row = overrides[run]
            checkpoint = directory / Path(row['checkpoint']).name
            selection = row.get('selection', 'indexed checkpoint')
        else:
            epoch = find_optimal_checkpoint_num_by_train_config(str(directory), config)
            checkpoint = directory / f'checkpoint_{epoch}.pt'
            selection = 'training loss'
        original = overrides.get(run, {}).get('original_checkpoint') or checkpoint.name
        model = VQVAE(config).to(DEVICE)
        rejected = set()
        while True:
            try:
                state = torch.load(checkpoint, weights_only=True, map_location=DEVICE)
                model.load_state_dict(state)
                break
            except (FileNotFoundError, EOFError, OSError, RuntimeError, pickle.UnpicklingError) as error:
                if run in overrides:
                    raise RuntimeError(f'Cannot load indexed checkpoint {checkpoint}') from error
                rejected.add(checkpoint)
                interval = config['checkpoint_interval']
                steps = config['max_iter_num'] // interval
                candidates = []
                for i in range(int(ITER_AFTER * steps), steps):
                    path = directory / f'checkpoint_{i*interval}.pt'
                    if path not in rejected and path.is_file() and path.stat().st_size:
                        candidates.append(i*interval)
                if not candidates:
                    raise RuntimeError(f'No readable checkpoint in {directory}') from error
                epoch = find_optimal_checkpoint_num(str(directory), config['train_record_path'], DEFAULT_KEYS, candidates)
                checkpoint = directory / f'checkpoint_{epoch}.pt'
                selection = 'best remaining training loss'
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        expected_digest = overrides.get(run, {}).get('checkpoint_sha256')
        if expected_digest and digest != expected_digest:
            raise ValueError(f'Indexed checksum disagrees with {checkpoint}')
        model.eval()
        codes = integer_codes(model, config['single_img_eval_set_path'])
        ratio = config['train_data_ratio']
        seed = config['random_split_seed'] + run
        observed, heldout = matched_split(config, ratio, seed)
        if set(observed + heldout) != {(a, b) for a in range(len(codes)) for b in range(len(codes)-a)}:
            raise ValueError('Expected the complete ordered addition table')
        results.append(dict(run=run, split_seed=seed, train_ratio=ratio, observed=observed,
                            predictions_addition=score(model, codes, heldout), checkpoint=checkpoint.name,
                            original_checkpoint=original, selection=selection,
                            checkpoint_sha256=digest))
    dest = experiment / 'PIPELINE_EVAL' / 'addition_sweep.json'
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(results, separators=(',', ':'), allow_nan=False))
    tmp.replace(dest)
