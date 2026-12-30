"""
src/mspa_image.py
Morpho-Spectral Projection Analysis for Hyperspectral Imagery (MSPA-Image v2).

Supervised, scikit-learn-compatible, and sensor-agnostic operator
for 3D hyperspectral cubes (H, W, D) or 2D spectral matrices (N, D)
in the VNIR (400-1000 nm) and VNIR-SWIR (350-2500 nm) domains.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin


class MSPAImage(BaseEstimator, TransformerMixin):
    """
    Morpho-Spectral Projection Analysis for Hyperspectral Imagery (MSPA-Image).

    Key extensions for HSI:
    - Universal radiometric conditioning [0, 1] (reflectance, uint16, radiance).
    - Edge-Preserving Spatial-Spectral Filtering (EPF / Guided Filter).
    - SNR-aware adaptive Savitzky-Golay derivatives (sg_width_nm=35, 9-band floor).
    - Regularized Red-Edge kinematics + non-destructive vegetation context ('additive').
    - Full canonical subspace of H (C - 1 axes) + compact Hybrid-mRMR selection
      for low-dimensional regimes (K = 4, 8, 16, 32, 64, 'auto').
    """

    VALLEYS: List[Tuple[str, float, float]] = [
        ("Chl",    560.0,  740.0),
        ("NIR_W1", 910.0, 1060.0),
        ("NIR_W2", 1130.0, 1280.0),
        ("SWIR1",  1520.0, 1760.0),
        ("SWIR2",  2050.0, 2360.0),
    ]

    WINDOWS: List[Tuple[str, float, float]] = [
        ("W1_Blue",      400.0,  510.0),
        ("W2_Green",     511.0,  620.0),
        ("W3_Red",       621.0,  685.0),
        ("W4_RedEdge",   686.0,  765.0),
        ("W5_NIR_Meso",  766.0,  910.0),
        ("W6_NIR_Water", 911.0, 1350.0),
        ("W7_SWIR1",    1450.0, 1790.0),
        ("W8_SWIR2",    1980.0, 2450.0),
    ]

    def __init__(
        self,
        n_components: Union[int, str] = 16,
        wavelengths: Optional[np.ndarray] = None,
        sg_mode: str = "adaptive",
        sg_width_nm: float = 35.0,
        sg_min_bands: int = 9,
        sg_fixed_window: int = 11,
        sg_poly: int = 2,
        shrinkage: float = 0.35,
        spatial_mode: str = "epf",
        spatial_radius: int = 2,
        spatial_radii: Sequence[int] = (2, 4),
        spatial_eps: float = 1e-3,
        bio_gating: str = "additive",
        use_modules: Sequence[str] = ("bio", "win", "can"),
        selection_mode: str = "hybrid_mrmr",
        canonical_ratio: float = 0.65,
        mrmr_lambda: float = 0.5,
        normalize_input: bool = True,
        max_fit_samples: Optional[int] = 25000,
        random_state: int = 42,
    ):
        self.n_components = n_components
        self.wavelengths = wavelengths
        self.sg_mode = sg_mode
        self.sg_width_nm = sg_width_nm
        self.sg_min_bands = sg_min_bands
        self.sg_fixed_window = sg_fixed_window
        self.sg_poly = sg_poly
        self.shrinkage = shrinkage
        self.spatial_mode = spatial_mode
        self.spatial_radius = spatial_radius
        self.spatial_radii = tuple(spatial_radii)
        self.spatial_eps = spatial_eps
        self.bio_gating = bio_gating
        self.use_modules = tuple(use_modules)
        self.selection_mode = selection_mode
        self.canonical_ratio = canonical_ratio
        self.mrmr_lambda = mrmr_lambda
        self.normalize_input = normalize_input
        self.max_fit_samples = max_fit_samples
        self.random_state = random_state

    @property
    def receptive_field_radius(self) -> int:
        if self.spatial_mode == "none":
            return 0
        if self.spatial_mode == "epf":
            return 2 * int(self.spatial_radius)
        if self.spatial_mode == "ms_epf":
            return 2 * int(max(self.spatial_radii)) if self.spatial_radii else 0
        if self.spatial_mode == "gaussian":
            return int(np.ceil(3.0 * max(0.5, float(self.spatial_radius) / 2.0)))
        return 0

    # ==========================================================================
    # 1. UNIVERSAL RADIOMETRIC CONDITIONING
    # ==========================================================================
    def _fit_radiometric_scaler(self, X_2d: np.ndarray) -> None:
        X = np.nan_to_num(X_2d.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        X = np.maximum(X, 0.0)
        D = X.shape[1]
        step = max(1, X.shape[0] // 50_000)
        sample = X[::step]

        band_hi = np.zeros(D, dtype=np.float32)
        for j in range(D):
            col = sample[:, j]
            pos = col[col > 0]
            if pos.size > 0:
                band_hi[j] = float(np.percentile(pos, 99.5))

        pos_hi = band_hi[band_hi > 0]
        if pos_hi.size == 0:
            self.rad_band_hi_ = np.ones(D, dtype=np.float32)
            self.rad_global_scale_ = 1.0
            return

        med_hi = float(np.median(pos_hi))
        sane_hi = pos_hi[pos_hi <= 10.0 * med_hi]
        gscale = float(np.max(sane_hi)) if sane_hi.size > 0 else float(np.max(pos_hi))
        self.rad_band_hi_ = np.where(band_hi > 0, band_hi, gscale).astype(np.float32)
        self.rad_global_scale_ = gscale if gscale > 1.2 else 1.0

    def _apply_radiometric_scaler(self, arr: np.ndarray) -> np.ndarray:
        out = np.nan_to_num(arr.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
        np.maximum(out, 0.0, out=out)
        if not self.normalize_input:
            return out
        if out.ndim == 3:
            np.minimum(out, self.rad_band_hi_[None, None, :], out=out)
        else:
            np.minimum(out, self.rad_band_hi_[None, :], out=out)
        if self.rad_global_scale_ > 1.2:
            np.divide(out, self.rad_global_scale_ + 1e-8, out=out)
        np.clip(out, 0.0, 1.0, out=out)
        return out

    # ==========================================================================
    # 2. UNSUPERVISED SPATIAL-SPECTRAL FILTERING (3D CUBE)
    # ==========================================================================
    @staticmethod
    def _guided_filter_cube(cube: np.ndarray, radius: int, eps: float) -> np.ndarray:
        win = 2 * int(radius) + 1
        I = np.mean(cube, axis=2).astype(np.float32)
        mean_I = uniform_filter(I, size=win, mode="nearest")
        mean_II = uniform_filter(I * I, size=win, mode="nearest")
        var_I = np.maximum(mean_II - mean_I * mean_I, 0.0)

        out = np.empty_like(cube, dtype=np.float32)
        for b in range(cube.shape[2]):
            p = cube[:, :, b]
            mean_p = uniform_filter(p, size=win, mode="nearest")
            mean_Ip = uniform_filter(I * p, size=win, mode="nearest")
            cov_Ip = mean_Ip - mean_I * mean_p
            a = cov_Ip / (var_I + eps)
            b_coef = mean_p - a * mean_I
            out[:, :, b] = (
                uniform_filter(a, size=win, mode="nearest") * I
                + uniform_filter(b_coef, size=win, mode="nearest")
            )
        return out

    def _apply_spatial_filter(self, cube: np.ndarray) -> np.ndarray:
        if self.spatial_mode == "none":
            return cube
        if self.spatial_mode == "epf":
            return self._guided_filter_cube(cube, int(self.spatial_radius), float(self.spatial_eps))
        if self.spatial_mode == "ms_epf":
            radii = [int(r) for r in self.spatial_radii if int(r) > 0]
            if not radii:
                return cube
            acc = np.zeros_like(cube, dtype=np.float32)
            for r in radii:
                acc += self._guided_filter_cube(cube, r, float(self.spatial_eps))
            return acc / float(len(radii))
        if self.spatial_mode == "gaussian":
            sigma = max(0.5, float(self.spatial_radius) / 2.0)
            out = np.empty_like(cube, dtype=np.float32)
            for b in range(cube.shape[2]):
                out[:, :, b] = gaussian_filter(cube[:, :, b], sigma=sigma, mode="nearest")
            return out
        raise ValueError(
            f"Invalid spatial_mode: '{self.spatial_mode}'. Use 'epf', 'ms_epf', 'none', or 'gaussian'."
        )

    def preprocess_cube(self, cube: np.ndarray) -> np.ndarray:
        cube_arr = np.asarray(cube, dtype=np.float32)
        if not hasattr(self, "rad_band_hi_"):
            self._fit_radiometric_scaler(cube_arr.reshape(-1, cube_arr.shape[2]))
        return self._apply_spatial_filter(self._apply_radiometric_scaler(cube_arr))

    # ==========================================================================
    # 3. SPECTRAL TOPOLOGY AND SNR-AWARE ADAPTIVE DERIVATIVES
    # ==========================================================================
    def _resolve_topology(self, D: int) -> None:
        if self.wavelengths is None:
            raise ValueError("Provide `wavelengths` (in nm) when instantiating MSPAImage.")
        wl = np.asarray(self.wavelengths, dtype=np.float64)
        if wl.size != D:
            raise ValueError(f"len(wavelengths)={wl.size} differs from the number of bands D={D}.")
        if np.nanmax(wl) < 20.0:
            wl = wl * 1000.0
        self.wavelengths_ = wl

        diffs = np.diff(wl)
        self.delta_med_ = float(np.median(diffs))
        thr = max(5.0 * self.delta_med_, 10.0)
        cuts = np.where(diffs > thr)[0] + 1
        self.contiguous_segments_ = [seg for seg in np.split(np.arange(D), cuts) if len(seg) > 0]

        self.segment_sg_params_: List[Tuple[int, float]] = []
        abs_min_w = self.sg_poly + 2 if (self.sg_poly + 2) % 2 == 1 else self.sg_poly + 3
        floor_w = max(abs_min_w, int(self.sg_min_bands))
        if floor_w % 2 == 0:
            floor_w += 1

        for seg in self.contiguous_segments_:
            seg_len = len(seg)
            if seg_len < abs_min_w:
                self.segment_sg_params_.append((0, self.delta_med_))
                continue
            seg_step = float(np.median(np.diff(wl[seg]))) if seg_len > 1 else self.delta_med_
            if self.sg_mode == "fixed":
                w_b = int(self.sg_fixed_window)
            else:
                w_b = max(floor_w, int(round(self.sg_width_nm / max(seg_step, 1e-6))))
            if w_b % 2 == 0:
                w_b += 1
            w_eff = min(w_b, seg_len if seg_len % 2 == 1 else seg_len - 1)
            self.segment_sg_params_.append((w_eff if w_eff >= abs_min_w else 0, seg_step))

        self.active_valleys_ = []
        for vname, lo, hi in self.VALLEYS:
            idx = np.where((wl >= lo) & (wl <= hi))[0]
            if idx.size >= 4 and (wl[idx[-1]] - wl[idx[0]]) / (hi - lo) >= 0.75:
                self.active_valleys_.append((vname, lo, hi, idx))

        self.re_idx_ = np.where((wl >= 680.0) & (wl <= 760.0))[0]
        self.nir_idx_ = np.where((wl >= 780.0) & (wl <= 900.0))[0]
        self.red_idx_ = np.where((wl >= 650.0) & (wl <= 685.0))[0]
        self.grn_idx_ = np.where((wl >= 530.0) & (wl <= 570.0))[0]

        self.active_windows_ = []
        for wname, lo, hi in self.WINDOWS:
            idx = np.where((wl >= lo) & (wl <= hi))[0]
            if idx.size >= 4:
                self.active_windows_.append((wname, lo, hi, idx))

    def _compute_derivatives(self, X0: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X1 = np.zeros_like(X0, dtype=np.float32)
        X2 = np.zeros_like(X0, dtype=np.float32)
        for seg, (w_eff, seg_step) in zip(self.contiguous_segments_, self.segment_sg_params_):
            if w_eff <= 0:
                continue
            sub = X0[:, seg]
            X1[:, seg] = savgol_filter(
                sub, window_length=w_eff, polyorder=self.sg_poly, deriv=1, delta=seg_step, axis=1
            )
            X2[:, seg] = savgol_filter(
                sub, window_length=w_eff, polyorder=self.sg_poly, deriv=2, delta=seg_step, axis=1
            )
        return X1, X2

    # ==========================================================================
    # 4. MODULE 1: ABSORPTION GEOMETRY AND REGULARIZED KINEMATICS
    # ==========================================================================
    def _compute_veg_gate(self, X0: np.ndarray) -> np.ndarray:
        if self.nir_idx_.size >= 2 and self.red_idx_.size >= 2:
            nir = np.mean(X0[:, self.nir_idx_], axis=1)
            red = np.mean(X0[:, self.red_idx_], axis=1)
            ndvi = (nir - red) / (nir + red + 1e-6)
            gate = 1.0 / (1.0 + np.exp(-8.0 * np.clip(ndvi - 0.15, -5.0, 5.0)))
            return gate.astype(np.float32)
        return np.ones(X0.shape[0], dtype=np.float32)

    def _extract_module1_raw(
        self, X0: np.ndarray, X1: np.ndarray, X2: np.ndarray
    ) -> Tuple[np.ndarray, List[str]]:
        feats: List[np.ndarray] = []
        names: List[str] = []
        wl = self.wavelengths_
        mult_gate = (self.bio_gating == "soft")
        add_gate = (self.bio_gating in {"additive", "soft"})
        gate = self._compute_veg_gate(X0) if add_gate else np.ones(X0.shape[0], dtype=np.float32)

        for vname, _, _, idx in self.active_valleys_:
            sub = X0[:, idx]
            w_sub = wl[idx]
            t = (w_sub - w_sub[0]) / max(w_sub[-1] - w_sub[0], 1e-8)
            chord = sub[:, [0]] * (1.0 - t[None, :]) + sub[:, [-1]] * t[None, :]
            dep = chord - sub
            dmax = np.max(dep, axis=1)
            area = np.mean(dep, axis=1)
            if mult_gate:
                dmax = dmax * gate
                area = area * gate
            feats.extend([dmax, area])
            names.extend([f"MSPA_BIO_Dmax_{vname}", f"MSPA_BIO_Area_{vname}"])

        if self.re_idx_.size >= 3:
            d1_re = X1[:, self.re_idx_]
            d2_re = X2[:, self.re_idx_]
            w_re = wl[self.re_idx_]
            w_mid = 0.5 * (w_re[0] + w_re[-1])
            pos_d1 = np.maximum(d1_re, 0.0)
            tau = 1e-5
            lam_re = (pos_d1 @ w_re + tau * w_mid) / (np.sum(pos_d1, axis=1) + tau)
            if mult_gate:
                lam_re = w_mid + gate * (lam_re - w_mid)

            feats.extend([
                np.max(d1_re, axis=1),
                np.mean(d1_re, axis=1),
                np.max(d2_re, axis=1) - np.min(d2_re, axis=1),
                lam_re,
            ])
            names.extend([
                "MSPA_BIO_RE_MaxSlope",
                "MSPA_BIO_RE_MeanSlope",
                "MSPA_BIO_RE_ConcavAmp",
                "MSPA_BIO_RE_Lambda",
            ])

        if self.nir_idx_.size >= 2 and self.red_idx_.size >= 2:
            feats.append(np.mean(X0[:, self.nir_idx_], axis=1) - np.mean(X0[:, self.red_idx_], axis=1))
            names.append("MSPA_BIO_Contrast_NIR_Red")
        if self.grn_idx_.size >= 2 and self.red_idx_.size >= 2:
            feats.append(np.mean(X0[:, self.grn_idx_], axis=1) - np.mean(X0[:, self.red_idx_], axis=1))
            names.append("MSPA_BIO_Contrast_Grn_Red")
        if add_gate:
            feats.append(gate)
            names.append("MSPA_BIO_VegGate")

        if not feats:
            return np.empty((X0.shape[0], 0), dtype=np.float32), []
        return np.column_stack(feats).astype(np.float32), names

    # ==========================================================================
    # 5. UTILITIES: Z-SCORE, GRAM-BASED SVD, FISHER, KNEEDLE, AND HYBRID-mRMR
    # ==========================================================================
    @staticmethod
    def _fit_zscore(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mu = np.mean(X, axis=0, dtype=np.float64).astype(np.float32)
        sd = np.std(X, axis=0, dtype=np.float64).astype(np.float32)
        sd = np.where(sd < 1e-8, 1.0, sd)
        return mu, sd

    @staticmethod
    def _apply_zscore(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
        return (X - mu) / sd

    @staticmethod
    def _fast_svd_right(Xc: np.ndarray, k_top: int) -> Tuple[np.ndarray, np.ndarray]:
        N, F = Xc.shape
        k_eff = min(k_top, N - 1, F)
        if k_eff <= 0:
            return np.ones(1, dtype=np.float64), np.eye(1, F, dtype=np.float64)

        if N >= F:
            G = Xc.T @ Xc
            G = 0.5 * (G + G.T)
            eigvals, eigvecs = eigh(G, subset_by_index=[F - k_eff, F - 1])
            order = np.argsort(eigvals)[::-1]
            S = np.sqrt(np.maximum(eigvals[order], 0.0))
            Vt = eigvecs[:, order].T
        else:
            _, S_all, Vt_all = np.linalg.svd(Xc, full_matrices=False)
            S, Vt = S_all[:k_eff], Vt_all[:k_eff]

        for i in range(Vt.shape[0]):
            if Vt[i, np.argmax(np.abs(Vt[i]))] < 0:
                Vt[i] *= -1.0
        return S, Vt

    @staticmethod
    def _fisher_scores(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
        classes = np.unique(y)
        C, K = len(classes), Z.shape[1]
        if C < 2 or K == 0:
            return np.ones(K, dtype=np.float64)
        means = np.array([np.mean(Z[y == c], axis=0) for c in classes], dtype=np.float64)
        stds = np.array([np.std(Z[y == c], axis=0) for c in classes], dtype=np.float64)
        return np.sqrt(np.std(means, axis=0) / (np.mean(stds, axis=0) + 1e-4))

    @staticmethod
    def _safe_abs_corr(Z: np.ndarray) -> np.ndarray:
        """Absolute correlation matrix immune to zero-variance columns (no RuntimeWarning)."""
        Z64 = np.asarray(Z, dtype=np.float64)
        Zc = Z64 - np.mean(Z64, axis=0, keepdims=True)
        norms = np.linalg.norm(Zc, axis=0)
        valid = norms > 1e-12
        Zn = np.zeros_like(Zc)
        Zn[:, valid] = Zc[:, valid] / norms[valid]
        corr = np.abs(Zn.T @ Zn)
        np.fill_diagonal(corr, 1.0)
        return np.clip(corr, 0.0, 1.0)

    def _fit_shrinkage_lda(
        self, X_in: np.ndarray, y: np.ndarray, n_axes: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N, F = X_in.shape
        classes = np.unique(y)
        C = len(classes)
        mu = np.mean(X_in, axis=0, dtype=np.float64)
        Xc = X_in.astype(np.float64) - mu

        P = min(N - 1, F, max(64, 2 * n_axes, 2 * C))
        S_P, Vt_P = self._fast_svd_right(Xc, k_top=P)
        P_eff = Vt_P.shape[0]
        U = Xc @ Vt_P.T

        S_W = np.zeros((P_eff, P_eff), dtype=np.float64)
        S_B = np.zeros((P_eff, P_eff), dtype=np.float64)
        u_global = np.mean(U, axis=0)

        for c in classes:
            Uc = U[y == c]
            if Uc.shape[0] < 1:
                continue
            u_c = np.mean(Uc, axis=0)
            diff_w = Uc - u_c
            S_W += diff_w.T @ diff_w
            diff_b = (u_c - u_global)[:, None]
            S_B += Uc.shape[0] * (diff_b @ diff_b.T)

        S_W /= max(N - C, 1)
        S_B /= max(N, 1)

        gamma = float(np.clip(self.shrinkage, 1e-4, 0.99))
        tr_avg = np.trace(S_W) / max(P_eff, 1)
        Sigma_W = (1.0 - gamma) * S_W + gamma * tr_avg * np.eye(P_eff)
        Sigma_W = 0.5 * (Sigma_W + Sigma_W.T)
        S_B = 0.5 * (S_B + S_B.T)

        eigvals, eigvecs = eigh(S_B, Sigma_W)
        order = np.argsort(eigvals)[::-1]
        n_sup = min(n_axes, max(C - 1, 1), P_eff)
        W_sup = eigvecs[:, order[:n_sup]]
        for j in range(W_sup.shape[1]):
            if W_sup[np.argmax(np.abs(W_sup[:, j])), j] < 0:
                W_sup[:, j] *= -1.0

        proj = Vt_P.T @ W_sup
        return (
            mu.astype(np.float32),
            proj.astype(np.float32),
            Vt_P.astype(np.float32),
            S_P.astype(np.float32),
        )

    @staticmethod
    def _kneedle_k(singular_values: np.ndarray, k_min: int = 4, k_max: int = 32) -> int:
        energy = np.cumsum(singular_values.astype(np.float64) ** 2)
        y_k = energy / (energy[-1] + 1e-12)
        P = min(len(y_k), max(k_max * 2, 48))
        y_sub = y_k[:P]
        if P <= k_min:
            return P
        y_norm = (y_sub - y_sub[0]) / max(y_sub[-1] - y_sub[0], 1e-12)
        x_norm = np.arange(P, dtype=np.float64) / max(P - 1, 1)
        return int(np.clip(int(np.argmax(np.abs(y_norm - x_norm))) + 1, k_min, min(k_max, P)))

    def _select_compact_features(
        self, Z_all: np.ndarray, y: np.ndarray, K_target: int, n_fixed_m12: int, n_h_can: int
    ) -> np.ndarray:
        M = Z_all.shape[1]
        if K_target >= M:
            return np.arange(M, dtype=int)

        f_raw = self._fisher_scores(Z_all, y)
        f_norm = (f_raw - np.min(f_raw)) / (np.max(f_raw) - np.min(f_raw) + 1e-12)
        if self.selection_mode == "fisher" or self.mrmr_lambda <= 0.0:
            return np.argsort(f_norm)[::-1][:K_target].astype(int)

        corr = self._safe_abs_corr(Z_all)
        lam = float(self.mrmr_lambda)

        # Hybrid-mRMR: protects the main conjugate-orthogonal axes of H (Module 3)
        # and complements them with lower-redundancy physical channels from M1 and M2.
        if self.selection_mode == "hybrid_mrmr" and n_h_can > 0:
            n_protect = min(n_h_can, max(1, int(np.ceil(self.canonical_ratio * K_target))))
            selected = list(range(n_fixed_m12, n_fixed_m12 + n_protect))
        else:
            selected = [int(np.argmax(f_norm))]

        rem = set(range(M)) - set(selected)
        while len(selected) < K_target and rem:
            rem_list = list(rem)
            max_c = np.max(corr[np.ix_(rem_list, selected)], axis=1)
            best = rem_list[int(np.argmax(f_norm[rem_list] - lam * max_c))]
            selected.append(best)
            rem.remove(best)
        return np.array(selected, dtype=int)

    # ==========================================================================
    # 6. UNIFIED FIT / TRANSFORM API (3D CUBE OR 2D MATRIX)
    # ==========================================================================
    def _extract_training_matrix(
        self, X: np.ndarray, y: np.ndarray, mask: Optional[np.ndarray], already_preprocessed: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        if X.ndim == 3:
            H, W, D = X.shape
            if y is None or y.ndim != 2 or y.shape != (H, W):
                raise ValueError("For a 3D cube (H, W, D), `y` must be a 2D map (H, W) with 0=unlabeled.")
            valid = (y > 0) if mask is None else ((y > 0) & mask.astype(bool))
            if already_preprocessed:
                cube_sp = X
                self.rad_band_hi_ = np.ones(D, dtype=np.float32)
                self.rad_global_scale_ = 1.0
            else:
                self._fit_radiometric_scaler(X[valid])
                cube_sp = self._apply_spatial_filter(self._apply_radiometric_scaler(X))
            X_tr, y_tr = cube_sp[valid], y[valid]

        elif X.ndim == 2:
            if y is None or y.ndim != 1 or len(y) != X.shape[0]:
                raise ValueError("For a 2D matrix (N, D), `y` must be a 1D vector of length N.")
            if already_preprocessed:
                X_tr = X
                self.rad_band_hi_ = np.ones(X.shape[1], dtype=np.float32)
                self.rad_global_scale_ = 1.0
            else:
                self._fit_radiometric_scaler(X)
                X_tr = self._apply_radiometric_scaler(X)
            y_tr = np.asarray(y)
        else:
            raise ValueError(f"Expected X with 2 or 3 dimensions, got {X.ndim}D.")

        if self.max_fit_samples is not None and X_tr.shape[0] > self.max_fit_samples:
            rng = np.random.default_rng(self.random_state)
            classes, counts = np.unique(y_tr, return_counts=True)
            sel = np.concatenate([
                rng.choice(
                    np.where(y_tr == c)[0],
                    size=min(cnt, max(min(cnt, 25), int(round(self.max_fit_samples * (cnt / len(y_tr)))))),
                    replace=False,
                )
                for c, cnt in zip(classes, counts)
            ])
            X_tr, y_tr = X_tr[sel], y_tr[sel]
        return X_tr, y_tr

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: np.ndarray,
        mask: Optional[np.ndarray] = None,
        already_preprocessed: bool = False,
    ) -> "MSPAImage":
        X_arr = X.to_numpy(dtype=np.float32) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float32)
        D = X_arr.shape[-1]
        self._resolve_topology(D)
        mods = set(self.use_modules)

        X0, y_tr = self._extract_training_matrix(X_arr, np.asarray(y), mask=mask, already_preprocessed=already_preprocessed)
        X1, X2 = self._compute_derivatives(X0)
        C = len(np.unique(y_tr))

        # --- Module 1 ---
        if "bio" in mods:
            Z1_raw, names1 = self._extract_module1_raw(X0, X1, X2)
            if Z1_raw.shape[1] > 0:
                self.bio_mu_, self.bio_sd_ = self._fit_zscore(Z1_raw)
                Z1 = self._apply_zscore(Z1_raw, self.bio_mu_, self.bio_sd_)
            else:
                self.bio_mu_, self.bio_sd_, Z1 = np.array([]), np.array([]), Z1_raw
        else:
            self.bio_mu_, self.bio_sd_, names1 = np.array([]), np.array([]), []
            Z1 = np.empty((X0.shape[0], 0), dtype=np.float32)

        # --- Module 2 ---
        self.win_params_, Z2_list, names2 = [], [], []
        if "win" in mods:
            for wname, _, _, idx in self.active_windows_:
                for m, Xm in [(0, X0), (1, X1), (2, X2)]:
                    sub = Xm[:, idx]
                    mu_w, sd_w = self._fit_zscore(sub)
                    sub_z = self._apply_zscore(sub, mu_w, sd_w)
                    _, Vt1 = self._fast_svd_right(sub_z.astype(np.float64), k_top=1)
                    v1 = Vt1[0].astype(np.float32)
                    self.win_params_.append((idx, m, mu_w, sd_w, v1))
                    Z2_list.append(sub_z @ v1)
                    names2.append(f"MSPA_WIN_{wname}_Ord{m}")

        if Z2_list:
            Z2_raw = np.column_stack(Z2_list).astype(np.float32)
            self.win_mu_, self.win_sd_ = self._fit_zscore(Z2_raw)
            Z2 = self._apply_zscore(Z2_raw, self.win_mu_, self.win_sd_)
        else:
            self.win_mu_, self.win_sd_ = np.array([]), np.array([])
            Z2 = np.empty((X0.shape[0], 0), dtype=np.float32)

        K_fixed = Z1.shape[1] + Z2.shape[1]

        # --- Module 3 (ALWAYS extracts all min(K_can, C-1) canonical axes of H first) ---
        self.can_projectors_, names3 = [], []
        n_h_can = 0
        if "can" in mods:
            M_tr = np.hstack([X0, X1, X2]).astype(np.float32)
            self.multi_mu_, self.multi_sd_ = self._fit_zscore(M_tr)
            M_z = self._apply_zscore(M_tr, self.multi_mu_, self.multi_sd_)

            w_raw = self._fisher_scores(M_z, y_tr)
            self.fisher_weights_ = (w_raw / (np.mean(w_raw) + 1e-12)).astype(np.float32)
            H_tr = M_z * self.fisher_weights_[None, :]

            if self.n_components == "auto":
                H_c = H_tr.astype(np.float64) - np.mean(H_tr, axis=0, dtype=np.float64)
                S_h, _ = self._fast_svd_right(H_c, k_top=min(64, H_c.shape[1], H_c.shape[0] - 1))
                K_can = max(min(C - 1, 24), self._kneedle_k(S_h, k_min=4, k_max=min(32, max(4, D - K_fixed))))
                K_target = min(D, K_fixed + K_can)
            else:
                K_target = min(int(self.n_components), D)
                K_can = (K_target - K_fixed) if (K_target >= K_fixed + 4) else max(K_target, min(max(C - 1, 8), 24))

            Z3_blocks = []
            # 1) Full canonical backbone of H (up to C - 1 axes)
            n_main_h = min(K_can, max(C - 1, 1))
            mu_H_ref, proj_H, Vt_H_ref, S_H_ref = self._fit_shrinkage_lda(H_tr, y_tr, n_axes=n_main_h)
            self.can_projectors_.append(("H", mu_H_ref, proj_H))
            Z3_blocks.append((H_tr - mu_H_ref) @ proj_H)
            n_h_can = proj_H.shape[1]

            # 2) If K_can > C - 1, complements with per-order directions (X0, X1, X2) + SVD residuals of H
            n_rem = K_can - n_h_can
            if n_rem > 0:
                n_per_ord = min(max(C - 1, 1), max(1, n_rem // 3), 4)
                for tag, mat in [("X0", M_z[:, :D]), ("X1", M_z[:, D:2 * D]), ("X2", M_z[:, 2 * D:])]:
                    if sum(b.shape[1] for b in Z3_blocks) >= K_can:
                        break
                    mu_t, proj_t, _, _ = self._fit_shrinkage_lda(mat, y_tr, n_axes=n_per_ord)
                    self.can_projectors_.append((tag, mu_t, proj_t))
                    Z3_blocks.append((mat - mu_t) @ proj_t)

            n_so_far = sum(b.shape[1] for b in Z3_blocks)
            if n_so_far < K_can:
                n_svd = min(K_can - n_so_far, Vt_H_ref.shape[0])
                scales = np.sqrt((S_H_ref[:n_svd] ** 2) / (S_H_ref[0] ** 2 + 1e-12)).astype(np.float32)
                V_comp = (Vt_H_ref[:n_svd].T * scales[None, :]).astype(np.float32)
                self.can_projectors_.append(("H_SVD", mu_H_ref, V_comp))
                Z3_blocks.append((H_tr - mu_H_ref) @ V_comp)

            Z3_raw = np.hstack(Z3_blocks)[:, :K_can].astype(np.float32)
            self.can_mu_, self.can_sd_ = self._fit_zscore(Z3_raw)
            Z3 = self._apply_zscore(Z3_raw, self.can_mu_, self.can_sd_)
            names3 = [f"MSPA_CAN_{k + 1:02d}" for k in range(Z3.shape[1])]
        else:
            Z3 = np.empty((X0.shape[0], 0), dtype=np.float32)
            K_target = K_fixed if self.n_components == "auto" else min(int(self.n_components), K_fixed)

        Z_all = np.hstack([Z1, Z2, Z3]).astype(np.float32)
        all_names = np.array(names1 + names2 + names3, dtype=object)
        self.all_fisher_scores_ = self._fisher_scores(Z_all, y_tr)

        if K_target < Z_all.shape[1]:
            self.selected_indices_ = self._select_compact_features(Z_all, y_tr, K_target, K_fixed, n_h_can)
        else:
            self.selected_indices_ = np.arange(Z_all.shape[1], dtype=int)

        self.feature_names_out_ = all_names[self.selected_indices_]
        self.selected_fisher_scores_ = self.all_fisher_scores_[self.selected_indices_]
        self.n_components_ = int(len(self.selected_indices_))
        self.k_can_ = int(Z3.shape[1])
        self.D_ = D
        return self

    def _transform_2d_chunk(self, X0: np.ndarray) -> np.ndarray:
        D = self.D_
        mods = set(self.use_modules)
        X1, X2 = self._compute_derivatives(X0)

        if "bio" in mods and len(self.bio_mu_) > 0:
            Z1_raw, _ = self._extract_module1_raw(X0, X1, X2)
            Z1 = self._apply_zscore(Z1_raw, self.bio_mu_, self.bio_sd_)
        else:
            Z1 = np.empty((X0.shape[0], 0), dtype=np.float32)

        if "win" in mods and self.win_params_:
            omap = {0: X0, 1: X1, 2: X2}
            Z2_raw = np.column_stack([
                self._apply_zscore(omap[m][:, idx], mu_w, sd_w) @ v1
                for idx, m, mu_w, sd_w, v1 in self.win_params_
            ]).astype(np.float32)
            Z2 = self._apply_zscore(Z2_raw, self.win_mu_, self.win_sd_)
        else:
            Z2 = np.empty((X0.shape[0], 0), dtype=np.float32)

        if "can" in mods and self.can_projectors_:
            M_z = self._apply_zscore(np.hstack([X0, X1, X2]).astype(np.float32), self.multi_mu_, self.multi_sd_)
            H = M_z * self.fisher_weights_[None, :]
            smap = {"X0": M_z[:, :D], "X1": M_z[:, D:2 * D], "X2": M_z[:, 2 * D:], "H": H, "H_SVD": H}
            Z3_raw = np.hstack([(smap[tag] - mu_t) @ proj_t for tag, mu_t, proj_t in self.can_projectors_])[:, :self.k_can_].astype(np.float32)
            Z3 = self._apply_zscore(Z3_raw, self.can_mu_, self.can_sd_)
        else:
            Z3 = np.empty((X0.shape[0], 0), dtype=np.float32)

        return np.hstack([Z1, Z2, Z3]).astype(np.float32)[:, self.selected_indices_]

    def transform(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        chunk_size: int = 50_000,
        already_preprocessed: bool = False,
    ) -> np.ndarray:
        X_arr = X.to_numpy(dtype=np.float32) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float32)

        if X_arr.ndim == 3:
            H, W, D = X_arr.shape
            cube_sp = X_arr if already_preprocessed else self._apply_spatial_filter(self._apply_radiometric_scaler(X_arr))
            X_flat = cube_sp.reshape(-1, D)
            out = np.empty((X_flat.shape[0], self.n_components_), dtype=np.float32)
            for s in range(0, X_flat.shape[0], chunk_size):
                out[s:s + chunk_size] = self._transform_2d_chunk(X_flat[s:s + chunk_size])
            return out.reshape(H, W, self.n_components_)

        if X_arr.ndim == 2:
            X_cond = X_arr if already_preprocessed else self._apply_radiometric_scaler(X_arr)
            out = np.empty((X_cond.shape[0], self.n_components_), dtype=np.float32)
            for s in range(0, X_cond.shape[0], chunk_size):
                out[s:s + chunk_size] = self._transform_2d_chunk(X_cond[s:s + chunk_size])
            return out

        raise ValueError(f"Expected X with 2 or 3 dimensions, got {X_arr.ndim}D.")

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return self.feature_names_out_

    def get_variable_catalog(self) -> pd.DataFrame:
        rows = []
        for idx, (name, fscore) in enumerate(zip(self.feature_names_out_, self.selected_fisher_scores_), start=1):
            mod = "Module_1_BIO" if name.startswith("MSPA_BIO") else (
                "Module_2_WIN" if name.startswith("MSPA_WIN") else "Module_3_CAN"
            )
            rows.append({"Channel": idx, "Name": name, "Module": mod, "Fisher_Score": round(float(fscore), 4)})
        return pd.DataFrame(rows)

    # ==========================================================================
    # 7. GEOREFERENCED GIS EXPORT (MULTIBAND AND SINGLE-BAND GeoTIFF)
    # ==========================================================================
    def export_geotiff(
        self,
        Z_cube: np.ndarray,
        out_path: Union[str, "Path"],
        reference_tif: Optional[Union[str, "Path"]] = None,
        mode: str = "both",          # 'multiband', 'singleband', or 'both'
        compress: str = "LZW",
        nodata: float = -9999.0,
        valid_mask: Optional[np.ndarray] = None,
    ) -> List[str]:
        """
        Exports the projected cube Z_cube (H, W, K) to GeoTIFF, preserving the CRS and
        geotransform from `reference_tif` (when provided), writing the semantic MSPA
        channel names to the band descriptions, and generating a CSV catalog.
        """
        from pathlib import Path
        try:
            import rasterio
            from rasterio.transform import Affine
        except ImportError as exc:
            raise ImportError(
                "Install `rasterio` (`pip install rasterio`) to export GeoTIFFs."
            ) from exc

        if Z_cube.ndim != 3:
            raise ValueError(f"Expected 3D cube (H, W, K), got {Z_cube.ndim}D.")

        H, W, K = Z_cube.shape
        names = (
            list(self.feature_names_out_)
            if hasattr(self, "feature_names_out_") and len(self.feature_names_out_) == K
            else [f"MSPA_Ch{i + 1:02d}" for i in range(K)]
        )

        # Inherits CRS and geotransform from the original hyperspectral raster, if available
        crs, transform = None, Affine.identity()
        if reference_tif is not None:
            with rasterio.open(reference_tif) as src:
                if (src.height, src.width) != (H, W):
                    raise ValueError(
                        f"Dimensions of Z_cube ({H}x{W}) differ from reference_tif ({src.height}x{src.width})."
                    )
                crs = src.crs
                transform = src.transform

        arr = np.asarray(Z_cube, dtype=np.float32).copy()
        if valid_mask is not None:
            arr[~valid_mask.astype(bool)] = np.float32(nodata)
        arr = np.nan_to_num(arr, nan=nodata, posinf=nodata, neginf=nodata)

        out_path = Path(out_path)
        saved_files: List[str] = []
        base_profile = {
            "driver": "GTiff",
            "height": H,
            "width": W,
            "dtype": "float32",
            "crs": crs,
            "transform": transform,
            "nodata": float(nodata),
            "compress": compress,
            "tiled": True,
            "BIGTIFF": "IF_SAFER",
        }

        if mode in {"multiband", "both"}:
            mb_file = out_path if out_path.suffix.lower() in {".tif", ".tiff"} else out_path / f"mspa_image_K{K}.tif"
            mb_file.parent.mkdir(parents=True, exist_ok=True)
            prof = {**base_profile, "count": K}
            with rasterio.open(mb_file, "w", **prof) as dst:
                for b in range(K):
                    dst.write(arr[:, :, b], b + 1)
                    dst.set_band_description(b + 1, str(names[b]))
                dst.update_tags(operator="MSPA-Image", n_components=str(K), spatial_mode=str(self.spatial_mode))
            saved_files.append(str(mb_file))

        if mode in {"singleband", "both"}:
            sb_dir = out_path.parent / f"{out_path.stem}_bands" if out_path.suffix.lower() in {".tif", ".tiff"} else out_path
            sb_dir.mkdir(parents=True, exist_ok=True)
            prof1 = {**base_profile, "count": 1}
            for b, ch_name in enumerate(names):
                safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in str(ch_name))
                fpath = sb_dir / f"{b + 1:02d}_{safe_name}.tif"
                with rasterio.open(fpath, "w", **prof1) as dst:
                    dst.write(arr[:, :, b], 1)
                    dst.set_band_description(1, str(ch_name))
                saved_files.append(str(fpath))

        # Saves the physical channel catalog alongside the GeoTIFFs
        if hasattr(self, "get_variable_catalog"):
            cat_dir = out_path.parent if out_path.suffix.lower() in {".tif", ".tiff"} else out_path
            cat_dir.mkdir(parents=True, exist_ok=True)
            cat_path = cat_dir / f"mspa_K{K}_channel_catalog.csv"
            self.get_variable_catalog().to_csv(cat_path, index=False)
            saved_files.append(str(cat_path))

        return saved_files

    def transform_geotiff(
        self,
        input_tif: Union[str, "Path"],
        out_path: Union[str, "Path"],
        mode: str = "both",
        chunk_size: int = 50_000,
        compress: str = "LZW",
        out_nodata: float = -9999.0,
    ) -> List[str]:
        """
        Complete 1-line operational workflow: reads an HSI GeoTIFF cube (D, H, W),
        respects the flightline nodata mask, projects with MSPA-Image, and exports
        the georeferenced physical channels to GeoTIFF.
        """
        try:
            import rasterio
        except ImportError as exc:
            raise ImportError(
                "Install `rasterio` (`pip install rasterio`) to use `transform_geotiff`."
            ) from exc

        with rasterio.open(input_tif) as src:
            cube_dhw = src.read().astype(np.float32)  # (D, H, W)
            src_nodata = src.nodata

        cube_hwd = np.transpose(cube_dhw, (1, 2, 0))  # (H, W, D)
        if src_nodata is not None and not np.isnan(src_nodata):
            valid_mask = np.any(cube_hwd != src_nodata, axis=2) & np.all(np.isfinite(cube_hwd), axis=2)
        else:
            valid_mask = np.all(np.isfinite(cube_hwd), axis=2) & (np.sum(np.abs(cube_hwd), axis=2) > 0)

        cube_clean = np.where(valid_mask[:, :, None], cube_hwd, 0.0)
        Z_cube = self.transform(cube_clean, chunk_size=chunk_size)

        return self.export_geotiff(
            Z_cube=Z_cube,
            out_path=out_path,
            reference_tif=input_tif,
            mode=mode,
            compress=compress,
            nodata=out_nodata,
            valid_mask=valid_mask,
        )