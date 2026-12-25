# -*- coding: utf-8 -*-
"""Inspect PyTorch weights with columns matching inspect_keras.py."""
import csv
import numpy as np
import torch
from p1model import DualNetworkPT

PT_PATH = 'p1model30k.pt'
CSV_PATH = 'p1model30kptcsv.csv'


def print_header(title):
    print('\n' + '=' * 60)
    print(title)
    print('=' * 60)


def inspect_pt(path):
    print_header('LOAD MODEL')
    model = DualNetworkPT()
    state = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    print('model =', path)

    print_header('MODEL SUMMARY')
    print(model)
    print_header('LAYERS')
    layers = list(model.named_modules())[1:]
    print('layer count =', len(layers))
    for name, layer in layers:
        print(f'{name:40s} {layer.__class__.__name__:20s}')

    print_header('WEIGHTS')
    weights = model.state_dict()
    print('weight count =', len(weights))
    total_params = 0
    fingerprint = 0.0
    rows = []
    for name, tensor in weights.items():
        arr = tensor.detach().cpu().numpy()
        params = int(arr.size)
        total_params += params
        mean = float(arr.mean())
        std = float(arr.std())
        fingerprint += mean
        print(f'{name:60s} {str(arr.shape):20s}')
        rows.append([
            name, str(arr.shape), params,
            float(arr.min()), float(arr.max()), mean, std,
            int(np.isnan(arr).sum()), int(np.isinf(arr).sum())
        ])

    print_header('PARAMETER SUMMARY')
    print('total parameters =', total_params)
    print_header('MODEL FINGERPRINT')
    print(fingerprint)
    with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['name', 'shape', 'params', 'min', 'max',
                         'mean', 'std', 'nan', 'inf'])
        writer.writerows(rows)
    print('saved :', CSV_PATH)


if __name__ == '__main__':
    inspect_pt(PT_PATH)
