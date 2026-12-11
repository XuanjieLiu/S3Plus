"""Matched random addend splits for deterministic number prototypes."""
import hashlib

import torch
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


def evaluate_run(config, run, ckpt, spec):
    probes = config['eval_config']['matched_pairs']
    seed = probes['seed'] + run
    # MultiImgDataset.f_list has the same ordering used by the training loader.
    data = MultiImgDataset(config['train_data_path'], cache_all=False)
    pairs = [tuple(map(int, name.split('-')[:2])) for name in data.f_list]
    if len(set(pairs)) != len(pairs):
        raise ValueError('Matched pair evaluation requires one image triplet per ordered pair')
    observed, heldout = split_train_holdout(pairs, probes['ratio'], seed)
    observed, heldout = sorted(observed), sorted(heldout)
    model, subtraction = readout(config, spec, ckpt)
    codes = integer_codes(model, config['single_img_eval_set_path'])
    if set(pairs) != {(m, n) for m in range(len(codes)) for n in range(len(codes)-m)}:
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
