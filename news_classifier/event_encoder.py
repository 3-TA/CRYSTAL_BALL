"""Pinned local MiniLM encoder. No chronological benchmark dependencies."""
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import numpy as np

ENCODER = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '8b3219a92973c328a8e22fadcfa821b5dc75636a'

def versions():
    result = {}
    for name in ('numpy', 'scipy', 'scikit-learn', 'torch', 'sentence-transformers', 'transformers', 'tokenizers'):
        try: result[name] = metadata.version(name)
        except metadata.PackageNotFoundError: result[name] = None
    return result


def embeddings(titles, threads, batch_size, cache_dir, offline=False):
    """Cache exact ordered text and pinned encoder/version; never cache labels."""
    meta = {'model': ENCODER, 'revision': REVISION, 'versions': versions(), 'normalized': True, 'dtype': 'float32'}
    key = hashlib.sha256(json.dumps([meta, list(titles)], ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (key + '.npy')
    def valid(a):
        return a.shape == (len(titles), 384) and a.dtype == np.float32 and np.isfinite(a).all() and np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-3)
    if path.exists():
        try:
            arr = np.load(path, allow_pickle=False)
            if valid(arr):
                print(f'Loaded {len(titles)} cached embeddings.', flush=True)
                return arr
        except (OSError, ValueError): pass
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise RuntimeError('Semantic dependencies missing. From NVDA run: python -m pip install -r requirements_semantic.txt (see README_semantic_experiment.txt).') from e
    torch.set_num_threads(threads)
    print(f'Encoding {len(titles)} headlines on CPU with {ENCODER} (first run downloads weights).', flush=True)
    encoder = SentenceTransformer(ENCODER, revision=REVISION, device='cpu', trust_remote_code=False, local_files_only=offline, model_kwargs={'use_safetensors': True})
    arr = np.asarray(encoder.encode(list(titles), batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True), dtype=np.float32)
    if not valid(arr): raise ValueError('Invalid embedding matrix.')
    # Exclusive temporary name to avoid simultaneous-run collisions.
    import tempfile
    with tempfile.NamedTemporaryFile(dir=cache_dir, suffix='.npy', delete=False) as f:
        tmp = Path(f.name)
        np.save(f, arr, allow_pickle=False)
    try: tmp.replace(path)
    finally: tmp.unlink(missing_ok=True)
    return arr

