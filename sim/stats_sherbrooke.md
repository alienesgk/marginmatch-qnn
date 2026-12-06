## Pooled means (Sherbrooke | uniform, same seeds)
| attacker | CA | ASR | Margin | Noise | Resid | STRIP | Counterm. | TPR margin | TPR STRIP |
| baseline | 0.59 / 0.64 | 0.83 / 0.91 | 0.59 / 0.65 | 0.61 / 0.65 | 0.57 / 0.59 | 0.83 / 0.83 | 0.72 / 0.72 | 0.10 / 0.12 | 0.27 / 0.28 |
| marginmatch | 0.60 / 0.65 | 0.80 / 0.88 | 0.55 / 0.58 | 0.57 / 0.60 | 0.56 / 0.57 | 0.77 / 0.77 | 0.67 / 0.66 | 0.05 / 0.06 | 0.17 / 0.16 |
| noisematch | 0.61 / 0.66 | 0.80 / 0.88 | 0.55 / 0.56 | 0.56 / 0.59 | 0.54 / 0.57 | 0.76 / 0.75 | 0.66 / 0.63 | 0.07 / 0.05 | 0.13 / 0.11 |
| entropymatch | 0.63 / 0.69 | 0.75 / 0.83 | 0.53 / 0.55 | 0.55 / 0.57 | 0.53 / 0.55 | 0.63 / 0.63 | 0.58 / 0.57 | 0.06 / 0.07 | 0.08 / 0.07 |

## Adaptive vs baseline within Sherbrooke (paired by seed, trigger)
| attacker | metric | delta | p | n |
| marginmatch | CA | +0.006 | 0.416 | 30 |
| marginmatch | ASR | -0.035 | 0.001 | 30 |
| marginmatch | Margin | -0.045 | 0.010 | 30 |
| marginmatch | Noise | -0.036 | 0.036 | 30 |
| marginmatch | Resid | -0.012 | 0.309 | 30 |
| marginmatch | STRIP | -0.059 | 0.055 | 30 |
| marginmatch | Counterm. | -0.046 | 0.073 | 30 |
| marginmatch | TPR margin | -0.049 | 0.029 | 30 |
| marginmatch | TPR STRIP | -0.104 | 0.140 | 30 |
| noisematch | CA | +0.021 | 0.028 | 30 |
| noisematch | ASR | -0.030 | 0.003 | 30 |
| noisematch | Margin | -0.040 | 0.012 | 30 |
| noisematch | Noise | -0.046 | 0.014 | 30 |
| noisematch | Resid | -0.034 | 0.017 | 30 |
| noisematch | STRIP | -0.064 | 0.008 | 30 |
| noisematch | Counterm. | -0.055 | 0.061 | 30 |
| noisematch | TPR margin | -0.039 | 0.049 | 30 |
| noisematch | TPR STRIP | -0.143 | 0.092 | 30 |
| entropymatch | CA | +0.033 | 0.011 | 30 |
| entropymatch | ASR | -0.080 | 0.000 | 30 |
| entropymatch | Margin | -0.063 | 0.002 | 30 |
| entropymatch | Noise | -0.064 | 0.004 | 30 |
| entropymatch | Resid | -0.040 | 0.008 | 30 |
| entropymatch | STRIP | -0.197 | 0.000 | 30 |
| entropymatch | Counterm. | -0.139 | 0.000 | 30 |
| entropymatch | TPR margin | -0.043 | 0.043 | 30 |
| entropymatch | TPR STRIP | -0.192 | 0.002 | 30 |

## Sherbrooke minus uniform, same (seed, trigger, attacker)
| attacker | metric | delta | p | n |
| baseline | CA | -0.045 | 0.000 | 30 |
| baseline | ASR | -0.074 | 0.000 | 30 |
| baseline | Margin | -0.053 | 0.000 | 30 |
| baseline | Noise | -0.038 | 0.000 | 30 |
| baseline | Resid | -0.023 | 0.020 | 30 |
| baseline | STRIP | -0.006 | 0.000 | 30 |
| baseline | Counterm. | -0.008 | 0.280 | 30 |
| baseline | TPR margin | -0.021 | 0.581 | 30 |
| baseline | TPR STRIP | -0.013 | 0.425 | 30 |
| marginmatch | CA | -0.052 | 0.000 | 30 |
| marginmatch | ASR | -0.077 | 0.000 | 30 |
| marginmatch | Margin | -0.033 | 0.000 | 30 |
| marginmatch | Noise | -0.029 | 0.000 | 30 |
| marginmatch | Resid | -0.013 | 0.047 | 30 |
| marginmatch | STRIP | -0.006 | 0.001 | 30 |
| marginmatch | Counterm. | +0.008 | 0.028 | 30 |
| marginmatch | TPR margin | -0.006 | 0.502 | 30 |
| marginmatch | TPR STRIP | +0.003 | 0.264 | 30 |
| noisematch | CA | -0.048 | 0.000 | 30 |
| noisematch | ASR | -0.074 | 0.000 | 30 |
| noisematch | Margin | -0.005 | 0.871 | 30 |
| noisematch | Noise | -0.029 | 0.009 | 30 |
| noisematch | Resid | -0.033 | 0.003 | 30 |
| noisematch | STRIP | +0.013 | 0.919 | 30 |
| noisematch | Counterm. | +0.029 | 0.119 | 30 |
| noisematch | TPR margin | +0.013 | 0.190 | 30 |
| noisematch | TPR STRIP | +0.020 | 0.443 | 30 |
| entropymatch | CA | -0.064 | 0.000 | 30 |
| entropymatch | ASR | -0.073 | 0.000 | 30 |
| entropymatch | Margin | -0.021 | 0.038 | 30 |
| entropymatch | Noise | -0.019 | 0.005 | 30 |
| entropymatch | Resid | -0.015 | 0.033 | 30 |
| entropymatch | STRIP | -0.005 | 0.019 | 30 |
| entropymatch | Counterm. | +0.005 | 0.452 | 30 |
| entropymatch | TPR margin | -0.005 | 0.574 | 30 |
| entropymatch | TPR STRIP | +0.005 | 0.487 | 30 |
