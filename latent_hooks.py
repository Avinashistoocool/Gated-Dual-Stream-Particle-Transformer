"""Classifier-input capture and ROOT/cache checks shared by latent workflows."""

from pathlib import Path

import numpy as np
import torch

from data.jetclass_cache import (BRANCHES, CLASS_LIST, CLASS_PREFIXES, _files_for_class,
                                 _process_chunk)


def classifier_input(model, features, pairs, mask):
    """Capture exactly the pre-classifier tensor during a real model forward."""
    captured = []

    def tap(_module, inputs):
        captured.append(inputs[0])

    handle = model.classifier.register_forward_pre_hook(tap)
    try:
        logits = model(features, pairs, mask=mask)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError(f"Expected one classifier call, got {len(captured)}")
    if not torch.allclose(model.classifier(captured[0]), logits, atol=1e-5, rtol=1e-5):
        raise RuntimeError("Captured representation fails classifier-logit check")
    return captured[0].detach().cpu().numpy(), logits.detach().cpu().numpy()


def verify_root_rows(cache, root_dir, indices):
    """Verify one selected cache jet per class against original ROOT preprocessing."""
    import uproot

    offsets = np.load(cache / "offsets.npy", mmap_mode="r")
    labels = np.load(cache / "labels.npy", mmap_mode="r")
    feat = np.memmap(cache / "feats.bin", dtype=np.float16, mode="r",
                     shape=(int(offsets[-1]), 17))
    vectors = np.memmap(cache / "vectors.bin", dtype=np.float32, mode="r",
                        shape=(int(offsets[-1]), 4))
    verified = []
    start = 0
    for label, prefix in enumerate(CLASS_PREFIXES.values()):
        selected = int(indices[labels[indices] == label][0])
        files = _files_for_class(str(root_dir), prefix)
        if not files:
            raise FileNotFoundError(f"No ROOT files for {CLASS_LIST[label]} in {root_dir}")
        found = False
        for file in files:
            with uproot.open(file) as root:
                tree = root["tree"]
                stop = start + tree.num_entries
                if not found and start <= selected < stop:
                    entry = selected - start
                    arrays = tree.arrays(BRANCHES, entry_start=entry,
                                         entry_stop=entry + 1, library="ak")
                    expected_f, expected_v, counts = _process_chunk(arrays, 128)
                    lo, hi = map(int, offsets[selected:selected + 2])
                    if labels[selected] != label or counts[0] != hi - lo:
                        raise ValueError(f"ROOT/cache count or label mismatch for jet {selected}")
                    np.testing.assert_array_equal(feat[lo:hi], expected_f)
                    np.testing.assert_allclose(vectors[lo:hi], expected_v, rtol=0, atol=0)
                    verified.append({"class": CLASS_LIST[label], "selected_cache_index": selected,
                                     "root_file": str(Path(file).resolve()), "root_entry": int(entry),
                                     "particles": int(counts[0]), "features_and_vectors_equal": True})
                    found = True
                start = stop
        if not found:
            raise ValueError(f"Selected jet {selected} absent from ROOT file sequence")
    return verified
