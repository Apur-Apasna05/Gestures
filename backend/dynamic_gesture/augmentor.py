"""
Dynamic Sequence Data Augmentation Pipeline for Samvaad (Phase 17).

Provides temporal interpolation (time warping), coordinate jitter, and spatial scaling
to robustify PyTorch recurrent sequence models against diverse signing speeds and distances.
"""

import numpy as np


class SequenceAugmentor:
    """
    Applies spatial and temporal augmentations to normalized landmark sequences (T, D).
    """

    @staticmethod
    def add_gaussian_jitter(sequence: np.ndarray, sigma: float = 0.015) -> np.ndarray:
        """
        Add subtle Gaussian noise to coordinate trajectories to simulate hand tremors and sensor noise.
        """
        noise = np.random.normal(0.0, sigma, sequence.shape).astype(np.float32)
        # Avoid perturbing zero-padded absent hands
        mask = (np.abs(sequence) > 1e-4).astype(np.float32)
        return sequence + (noise * mask)

    @staticmethod
    def time_warp(sequence: np.ndarray, speed_factor: float = 1.0) -> np.ndarray:
        """
        Temporally stretch or compress a sequence (T, D) using linear interpolation.

        Args:
            sequence: Array of shape (T, D).
            speed_factor: < 1.0 slows down, > 1.0 speeds up.

        Returns:
            Warpped array of identical shape (T, D).
        """
        seq_len, feat_dim = sequence.shape
        if seq_len <= 1:
            return sequence.copy()

        orig_indices = np.linspace(0, seq_len - 1, seq_len)
        new_len = max(2, int(seq_len / speed_factor))
        warp_indices = np.linspace(0, seq_len - 1, new_len)

        # Interpolate across time for all dimensions
        interpolated = np.zeros((new_len, feat_dim), dtype=np.float32)
        for d in range(feat_dim):
            interpolated[:, d] = np.interp(warp_indices, orig_indices, sequence[:, d])

        # Resample or pad back to standard target sequence length (T, D)
        final_seq = np.zeros((seq_len, feat_dim), dtype=np.float32)
        final_indices = np.linspace(0, new_len - 1, seq_len)
        for d in range(feat_dim):
            final_seq[:, d] = np.interp(final_indices, np.arange(new_len), interpolated[:, d])

        return final_seq

    @staticmethod
    def scale_trajectory(sequence: np.ndarray, scale_factor: float = 1.0) -> np.ndarray:
        """
        Scale spatial amplitude of movement trajectory.
        """
        return (sequence * scale_factor).astype(np.float32)

    def augment(
        self,
        sequence: np.ndarray,
        jitter_sigma: float = 0.01,
        speed_factor: float = 1.0,
        scale_factor: float = 1.0,
    ) -> np.ndarray:
        """
        Apply composite spatial and temporal sequence augmentation.
        """
        out = self.time_warp(sequence, speed_factor=speed_factor)
        out = self.scale_trajectory(out, scale_factor=scale_factor)
        out = self.add_gaussian_jitter(out, sigma=jitter_sigma)
        return out
