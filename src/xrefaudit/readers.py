"""Multi-reader references: per-image reads, the consensus share, majority labels, and reader resampling.

A multi-reader reference gives each image several independent reads (one row per read, one column per concept,
values 0/1). The consensus share q of an image is the mean of its reads; the majority label is 1 if q > 0.5,
0 if q < 0.5 and undefined (NaN) on a tie.

Inside the image bootstrap, the reads of each drawn image can be resampled with replacement as well, so that the
interval reflects reader variation and not only image variation. The draws use the caller's numpy RandomState, one
randint call per drawn image, in the order the images were drawn.

Ported from Paper 3's v5_score_driver.py (easy_q, labels_from_q) and v6_score_driver.py (easy_q_ext, the q part);
same draws and arithmetic.
"""
import numpy as np


def read_lists(reads, read_img, n_images):
    """Split a stacked read table (n_reads, C) into one (n_i, C) array per image, using read_img (n_reads,)."""
    reads, read_img = np.asarray(reads, float), np.asarray(read_img, int)
    return [reads[read_img == i] for i in range(n_images)]


def consensus_share(lists, idx, rs=None):
    """Share q (len(idx), C) of reads marking each concept, for the images idx in order.
    With rs (numpy RandomState), each image's reads are first resampled with replacement (n_i draws)."""
    q = np.empty((len(idx), lists[0].shape[1]))
    for k, i in enumerate(idx):
        rd = lists[i]
        if rs is not None:
            rd = rd[rs.randint(0, len(rd), len(rd))]
        q[k] = rd.mean(0)
    return q


def majority_labels(q):
    """1 where q > 0.5, 0 where q < 0.5, NaN on a tie."""
    return np.where(q > 0.5, 1.0, np.where(q < 0.5, 0.0, np.nan))


def resampled_labels(lists):
    """A relabel function for bootstrap.bootstrap_references: majority labels from resampled reads."""
    def relabel(idx, rs):
        return majority_labels(consensus_share(lists, idx, rs))
    return relabel
