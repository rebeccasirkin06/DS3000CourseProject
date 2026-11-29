"""DS3000 Group 02: locked XGBoost inference on CPU.
Run on laptop first, then on Pi with --reference laptop_results.json.
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import psutil
import pandas as pd
from scipy.io import arff
import xgboost as xgb


def preprocess(raw, medians, means, scales):
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != len(medians) or np.isinf(raw).any():
        raise ValueError('Expected a 2D array of raw features; NaN is allowed, infinity is not.')
    return (np.where(np.isnan(raw), medians, raw) - means) / scales


def benchmark(fn, repeats):
    for _ in range(10):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        times.append((time.perf_counter_ns() - start) / 1e6)    
        return {'mean_ms': float(np.mean(times)), 'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95)), 'repeats': repeats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path(__file__).with_name('final_model.npz'))
    parser.add_argument('--dataset', type=Path, default=Path(__file__).with_name('miami2016.arff'))
    parser.add_argument('--reference', type=Path, help='Laptop benchmark JSON for numerical comparison')
    parser.add_argument('--output', type=Path, default=Path('deployment_results.json'))
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=100)
    args = parser.parse_args()
    if args.threads < 1 or args.repeats < 1:
        parser.error('threads and repeats must be positive')
    process = psutil.Process()
    rss_before = process.memory_info().rss
    start = time.perf_counter()
    with np.load(args.checkpoint, allow_pickle=False) as cp:
        names = cp['feature_names'].tolist()
        medians = cp['imputer_medians'].astype(np.float64)
        means = cp['scaler_mean'].astype(np.float64)
        scales = cp['scaler_scale'].astype(np.float64)
        model_bytes = cp['model_json'].astype(np.uint8).tobytes()
        training_version = str(cp['xgboost_version'].item())
    if len(names) != len(set(names)) or any(a.shape != (len(names),) or not np.isfinite(a).all() for a in (medians, means, scales)) or np.any(scales <= 0):
        raise ValueError('Invalid checkpoint preprocessing metadata')
    model = xgb.Booster()
    model.load_model(bytearray(model_bytes))
    model.set_param({'device': 'cpu', 'nthread': args.threads})
    load_ms = (time.perf_counter() - start) * 1000
    rss_loaded = process.memory_info().rss
    if model.num_features() != len(names):
        raise ValueError('Checkpoint feature count does not match model')
    data, _ = arff.loadarff(str(args.dataset))
    df = pd.DataFrame(data)
    # Synthetic inputs based only on fitted training statistics; no test rows used.
    # ARFF is loaded to verify the input schema, not to select evaluation rows.
    if not set(names).issubset(df.columns):
        raise ValueError('Dataset is missing checkpoint features')
    rng = np.random.default_rng(42)
    raw = np.tile(medians, (100, 1))
    # Vary living and land area around training medians for a synthetic smoke test.
    for name in ('TOT_LVG_AREA', 'LND_SQFOOT'):
        j = names.index(name)
        raw[:, j] = medians[j] * rng.uniform(0.8, 1.2, len(raw))
    raw[0] = medians
    input_hash = hashlib.sha256(raw.astype('<f8').tobytes()).hexdigest()
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    dataset_hash = hashlib.sha256(args.dataset.read_bytes()).hexdigest()

    def transform(rows):
        return preprocess(rows, medians, means, scales)

    def predict(processed):
        return model.inplace_predict(processed)

    def end_to_end(rows):
        return predict(transform(rows))

    processed = transform(raw)
    predictions = end_to_end(raw).astype(np.float64)
    agreement = None
    comparison = {'passed': None, 'status': 'No laptop reference supplied'}
    if args.reference:
        ref = json.loads(args.reference.read_text(encoding='utf-8'))
        for key, value in [('checkpoint_sha256', checkpoint_hash), ('input_sha256', input_hash), ('dataset_sha256', dataset_hash)]:
            if ref.get(key) != value:
                raise ValueError(f'Reference mismatch: {key}')
        reference = np.asarray(ref['predictions_usd'], dtype=np.float64)
        if reference.shape != predictions.shape or not np.isfinite(reference).all():
            raise ValueError('Invalid reference predictions')
        diff = np.abs(predictions - reference)
        agreement = bool(np.allclose(predictions, reference, rtol=1e-6, atol=0.01))
        comparison = {'passed': agreement, 'rtol': 1e-6, 'atol_usd': 0.01,
                      'max_abs_difference_usd': float(diff.max()), 'mean_abs_difference_usd': float(diff.mean())}
    timings = {'single_model': benchmark(lambda: predict(processed[:1]), args.repeats),
               'single_end_to_end': benchmark(lambda: end_to_end(raw[:1]), args.repeats),
               'batch_model': benchmark(lambda: predict(processed), args.repeats),
               'batch_end_to_end': benchmark(lambda: end_to_end(raw), args.repeats)}
    # Sustained workload: process CPU time / elapsed wall time, in percent of one core.
    cpu_start = process.cpu_times()
    wall_start = time.perf_counter()
    peak_sampled_rss = process.memory_info().rss
    batches = 0
    while time.perf_counter() - wall_start < 3:
        end_to_end(raw)
        batches += 1
        peak_sampled_rss = max(peak_sampled_rss, process.memory_info().rss)
    elapsed = time.perf_counter() - wall_start
    cpu_end = process.cpu_times()
    cpu_percent = 100 * ((cpu_end.user + cpu_end.system) - (cpu_start.user + cpu_start.system)) / elapsed
    mib = 1024 ** 2
    board_path = Path('/proc/device-tree/model')
    board = board_path.read_bytes().decode(errors='replace').strip('\x00') if board_path.exists() else platform.node()
    results = {'hardware': {'device': board, 'platform': platform.platform(), 'architecture': platform.machine(),
                            'logical_cpus': psutil.cpu_count(), 'total_ram_mib': psutil.virtual_memory().total / mib},
               'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'xgboost': xgb.__version__, 'psutil': psutil.__version__},
               'checkpoint_sha256': checkpoint_hash, 'dataset_sha256': dataset_hash, 'input_sha256': input_hash,
               'input_source': '100 synthetic training-median-based properties; ARFF schema checked', 'training_xgboost_version': training_version,
               'checkpoint_bytes': args.checkpoint.stat().st_size, 'model_bytes': len(model_bytes),
               'features': names, 'boosting_rounds': model.num_boosted_rounds(), 'threads': args.threads,
               'batch_size': len(raw), 'load_ms': load_ms, 'latency': timings,
               'resources': {'rss_before_load_mib': rss_before / mib, 'rss_after_load_mib': rss_loaded / mib,
                             'peak_sampled_rss_mib': peak_sampled_rss / mib, 'process_cpu_percent_one_core': cpu_percent,
                             'sustained_seconds': elapsed, 'properties_per_second': batches * len(raw) / elapsed},
               'agreement': comparison,
               'predictions_usd': predictions.tolist()}
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Device: {board}\nFirst predicted sale price: ${predictions[0]:,.2f}')
    print(f'Median single-house end-to-end latency: {timings["single_end_to_end"]["median_ms"]:.3f} ms')
    print("Agreement:", comparison)
    print(f'Results saved to {args.output}')
    return 1 if agreement is False else 0


if __name__ == '__main__':
    raise SystemExit(main())


