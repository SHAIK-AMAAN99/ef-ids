# Dashboard screenshot verification

The author supplied two record-analysis captures of the Flask dashboard serving the round-18 global checkpoint. The figure PNGs are byte-identical to the originals. Both captures already exclude the browser chrome. No personal information was removed, and the images were embedded without cropping or annotation.

| Check | Figure 5.7, Benign capture | Figure 5.8, attack capture |
| --- | --- | --- |
| Supplied file | `Screenshot 2026-12-07 195032.png` | `Screenshot 2026-12-07 195014.png` |
| Report asset | `figures/dashboard_normal.png` | `figures/dashboard_attack.png` |
| Status | NORMAL | ATTACK |
| Predicted class | Benign | Mirai: Scan |
| Displayed softmax confidence | 100.00% | 100.00% |
| Visible request input | The `features` array starts with `1.892021894454956`, `67.05429077148438` and `42.26670837402344`. | The input is scrolled into the array. Visible values include `0.0`, `1.0` and `1507653120.0`. |
| Filtered-test offset | None displayed | None displayed |
| Reconstruction panel | Collapsed, with the error hidden | Collapsed, with the error hidden |

## Top SHAP features in display order

| Rank | Figure 5.7 | Figure 5.8 |
| --- | --- | --- |
| 1 | `MI_dir_L0.1_weight` | `HpHp_L5_covariance` |
| 2 | `H_L0.1_weight` | `HpHp_L3_covariance` |
| 3 | `MI_dir_L0.01_weight` | `HpHp_L1_covariance` |
| 4 | `H_L0.01_weight` | `HpHp_L5_pcc` |
| 5 | `H_L1_weight` | `HpHp_L3_pcc` |
| 6 | `MI_dir_L1_weight` | `HH_L1_covariance` |
| 7 | `HH_jit_L0.1_weight` | `HH_L0.01_radius` |
| 8 | `HpHp_L1_weight` | `HpHp_L1_pcc` |
| 9 | `HH_L0.1_weight` | `HpHp_L1_radius` |
| 10 | `HH_L0.01_std` | `H_L0.1_mean` |

## Comparison with Table 5.15

Neither screenshot shows either archived record in Table 5.15. For Figure 5.7, the displayed 100.00% is the percentage equivalent of the archived Benign/NORMAL confidence of 1.000000 at filtered-test offset 2. The archived input begins with `1.9965858459472656`, `60.0` and `4.550000242027619e-13`. The highest-ranked feature in the screenshot is `MI_dir_L0.1_weight` (+25.294), while the archived response ranks `H_L0.1_weight` (+25.993 when rounded to three decimals) first.

Figure 5.8 displays Mirai: Scan at 100.00%. The archived ATTACK response at offset 0 predicts Mirai: UDP at 0.902312, which displays as 90.23%. The screenshots do not expose reconstruction errors for comparison with the archived 7.1981612 × 10⁻⁶ and 1.4525303 × 10⁻⁶.

Sources include the two figure PNGs, the display rounding in `efids/web/static/console.js`, and `runs/step10_verify_20261129_145227_06787c/http/` (`selection.json`, `benign.request.json`, `benign.response.json` and `attack.response.json`).
