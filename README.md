# Mitigating Missingness Shortcuts and Calibration Collapse in Multimodal Skin Lesion Diagnosis

A patient-level 5-fold benchmark investigating **block-wise missingness shortcuts**, **calibration collapse**, and **high-confidence malignancy false negatives** under missing clinical metadata on the **PAD-UFES-20** dataset (2,298 smartphone images across 1,373 patients).

## Key Findings

1. **Deterministic Missingness Shortcut in PAD-UFES-20:** Eleven clinical attributes are systematically missing in non-biopsied benign cases and present in biopsied malignant cases. Standard multimodal models exploit this missingness pattern as a shortcut during training.
2. **Catastrophic Failure Under Missing Metadata ($r = 0\%$):**
   - `MetaBlock` achieves the highest accuracy at full metadata (`BACC = 0.7519`), but collapses completely when metadata is absent (`BACC = 0.3688`, `ECE = 0.3467`, `MEL Recall = 0.000` across all 5 folds, and `43.05%` high-confidence malignancy false negatives).
   - `ConcatMasked` (random field-level masking during training) reduces but does not eliminate shortcut contamination (`BACC = 0.5994`, `ECE = 0.1567`, `HC_Malig_FN = 10.63%` at $r = 0\%$, still underperforming `ImageOnly`).
3. **Structural Mitigation via Availability-Gated Evidential Fusion (`GatedTMC` / `PseudoGatedTMC`):**
   - Gating metadata evidence by the observed field availability ratio $r_{\text{obs}} \in [0,1]$ enforces $u^{\text{meta}} = 1$ at $r = 0\%$, mathematically preventing missing-metadata shortcut leakage into the visual branch.
   - Without post-hoc calibration, `GatedTMC` reaches `ECE = 0.0632`, `BACC = 0.6484`, and `MEL Recall = 0.797` at $r = 0\%$.
   - Paired patient-clustered bootstrap tests ($B = 500$, 1,373 patients) confirm statistically significant gains of `PseudoGatedTMC` over `ConcatUnmasked`, `MetaBlock`, and `ConcatMasked` at $r = 0\%$ across `BACC` ($p \le 0.008$), `ECE` ($p = 0.002$), and `HC_Malig_FN` ($p = 0.002$).
4. **Post-Hoc Availability-Aware Temperature Scaling $T(r)$:**
   - Across all three softmax architectures, optimal temperature increases monotonically as metadata disappears ($T(100\%) \to T(0\%)$: `1.39 -> 2.01` for `ConcatUnmasked`, `1.68 -> 2.58` for `MetaBlock`, `1.64 -> 1.79` for `ConcatMasked`).
   - A 2-parameter temperature model $T(r) = \text{softplus}(a + b(1 - r))$ consistently outperforms constant temperature scaling (`T_const_100` and `T_const_all`) on out-of-fold `Mean ECE` and `HC_Malig_FN` at $r = 0\%$.

## Experimental Results (5-Fold Patient-Level Cross-Validation)

### Table 1: Missing-Metadata Stress Test (Mean +/- Std over 5 Folds)

| Model | $r$ | BACC | ECE (Uncal.) | MEL Recall | HC Malig. FN ($\ge 0.80$) | AURC |
|---|---:|---:|---:|---:|---:|---:|
| ImageOnly | N/A | 0.6613 +/- 0.0111 | 0.1170 +/- 0.0254 | 0.778 +/- 0.123 | 0.0472 +/- 0.0238 | 0.1887 +/- 0.0264 |
| ConcatUnmasked | 100% | 0.7491 +/- 0.0178 | 0.0897 +/- 0.0272 | 0.846 +/- 0.142 | 0.0239 +/- 0.0193 | 0.1094 +/- 0.0278 |
| ConcatUnmasked | 40% | 0.6462 +/- 0.0138 | 0.1301 +/- 0.0363 | 0.677 +/- 0.230 | 0.0711 +/- 0.0325 | 0.1735 +/- 0.0341 |
| ConcatUnmasked | 0% | 0.4711 +/- 0.0586 | 0.2126 +/- 0.1114 | 0.195 +/- 0.203 | 0.2048 +/- 0.1795 | 0.3206 +/- 0.0381 |
| MetaBlock | 100% | **0.7519 +/- 0.0349** | 0.1099 +/- 0.0286 | 0.844 +/- 0.111 | 0.0391 +/- 0.0257 | **0.0927 +/- 0.0283** |
| MetaBlock | 40% | 0.6040 +/- 0.0286 | 0.1781 +/- 0.0365 | 0.544 +/- 0.132 | 0.1126 +/- 0.0520 | 0.1762 +/- 0.0197 |
| MetaBlock | 0% | 0.3688 +/- 0.0299 | 0.3467 +/- 0.0659 | 0.000 +/- 0.000 | 0.4305 +/- 0.2125 | 0.4358 +/- 0.0647 |
| ConcatMasked | 100% | 0.7263 +/- 0.0205 | 0.1059 +/- 0.0242 | **0.861 +/- 0.109** | 0.0307 +/- 0.0130 | 0.1277 +/- 0.0356 |
| ConcatMasked | 40% | **0.6870 +/- 0.0183** | 0.1189 +/- 0.0345 | **0.828 +/- 0.076** | 0.0447 +/- 0.0228 | **0.1515 +/- 0.0351** |
| ConcatMasked | 0% | 0.5994 +/- 0.0245 | 0.1567 +/- 0.0354 | 0.609 +/- 0.141 | 0.1063 +/- 0.0428 | 0.2255 +/- 0.0422 |
| GatedTMC (2-View) | 100% | 0.6899 +/- 0.0315 | **0.0816 +/- 0.0267** | 0.835 +/- 0.144 | **0.0054 +/- 0.0059** | 0.1746 +/- 0.0331 |
| GatedTMC (2-View) | 40% | 0.6607 +/- 0.0290 | **0.0737 +/- 0.0212** | 0.797 +/- 0.164 | **0.0141 +/- 0.0181** | 0.2073 +/- 0.0403 |
| GatedTMC (2-View) | 0% | **0.6484 +/- 0.0251** | **0.0632 +/- 0.0294** | **0.797 +/- 0.164** | 0.0232 +/- 0.0188 | 0.2255 +/- 0.0446 |
| PseudoGatedTMC (3-View) | 100% | 0.7098 +/- 0.0160 | 0.0978 +/- 0.0203 | 0.811 +/- 0.170 | 0.0422 +/- 0.0135 | 0.1878 +/- 0.0929 |
| PseudoGatedTMC (3-View) | 40% | 0.6731 +/- 0.0236 | 0.0780 +/- 0.0231 | 0.729 +/- 0.209 | 0.0358 +/- 0.0099 | 0.2143 +/- 0.0874 |
| PseudoGatedTMC (3-View) | 0% | 0.6385 +/- 0.0273 | 0.0675 +/- 0.0234 | 0.670 +/- 0.208 | **0.0146 +/- 0.0096** | 0.2255 +/- 0.0919 |

### Table 2: Leak-Free 5-Fold Out-of-Fold Calibration (All 2,298 Samples)

| Model | Calibration | Learned $T(100\%) \to T(0\%)$ | ECE (100%) | ECE (40%) | ECE (0%) | Mean ECE | HC Malig. FN (0%) |
|---|---|---:|---:|---:|---:|---:|---:|
| ConcatUnmasked | Uncalibrated | - | 0.0765 | 0.1191 | 0.2039 | 0.1221 | 0.2084 |
| ConcatUnmasked | $T_{\text{const}}$ (fit @ 100%) | - | 0.0502 | 0.0555 | 0.1164 | 0.0618 | 0.1065 |
| ConcatUnmasked | $T_{\text{const}}$ (fit @ all $r$) | - | 0.0624 | 0.0491 | 0.0850 | 0.0550 | 0.0808 |
| ConcatUnmasked | **$T(r)$ (Proposed)** | `1.39 -> 2.01` | **0.0491** | 0.0501 | **0.0592** | **0.0467** | **0.0487** |
| MetaBlock | Uncalibrated | - | 0.1002 | 0.1705 | 0.3459 | 0.1810 | 0.4242 |
| MetaBlock | $T_{\text{const}}$ (fit @ 100%) | - | **0.0369** | 0.0562 | 0.1892 | 0.0702 | 0.1873 |
| MetaBlock | $T_{\text{const}}$ (fit @ all $r$) | - | 0.0494 | **0.0412** | 0.1396 | 0.0580 | 0.1139 |
| MetaBlock | **$T(r)$ (Proposed)** | `1.68 -> 2.58` | 0.0388 | 0.0413 | **0.0824** | **0.0445** | **0.0468** |
| ConcatMasked | Uncalibrated | - | 0.0932 | 0.1079 | 0.1532 | 0.1119 | 0.1056 |
| ConcatMasked | $T_{\text{const}}$ (fit @ 100%) | - | **0.0471** | 0.0390 | 0.0493 | 0.0445 | 0.0413 |
| ConcatMasked | $T_{\text{const}}$ (fit @ all $r$) | - | 0.0476 | 0.0373 | 0.0450 | 0.0431 | 0.0395 |
| ConcatMasked | **$T(r)$ (Proposed)** | `1.64 -> 1.79` | 0.0477 | **0.0356** | **0.0400** | **0.0417** | **0.0358** |

## Visual Summary

![Missing-Metadata Stress Test](figures/fig1_stress_test.png)
![Reliability Diagrams at r=0%](figures/fig2_reliability_r0.png)

## Reproduction

1. Download the **PAD-UFES-20** dataset (Pacheco et al., *Data in Brief*, 2020).
2. Generate or load the leak-free patient-level 5-fold split (`seed = 97`) from `results/pad_ufes_20_folds.csv`.
3. Run `notebooks/03_5fold_benchmark.ipynb` on a CUDA-enabled GPU (tested on NVIDIA Tesla T4; ~75 minutes for all 6 models x 5 folds).

```bash
pip install torch torchvision scikit-learn scipy pandas numpy matplotlib pillow
