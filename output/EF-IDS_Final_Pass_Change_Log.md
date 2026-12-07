# EF-IDS final pass change log

## Edits

- `report/frontmatter/abstract.tex:29` now states that the dashboard was exercised with two loopback HTTP requests and points to Table 5.15. [VERIFICATION.md][http-summary] · [Archived selection][selection] · [Benign response][benign-response] · [Attack response][attack-response]
- `report/chapters/chapter5_testing.tex:249` expands the Table 5.14 caption to identify the probes as the first three of the 100 explanation rows used for importance and to identify the shared set of 100 background rows. The short list title is “SHAP explainer comparison on three explanation probes.” [shap_importance.json][importance] · [verification.json][bundle-verification] · [README.md][shap-readme]
- `report/chapters/chapter5_testing.tex:285` defines the nine-class count in the Figure 5.6 source note as the number of distinct predicted class IDs among the 100 explanation rows. The other source sentences and the numerical caption were verified against the bundle. [shap_importance.json][importance] · [verification.json][bundle-verification] · [Bundle label map][labels]
- `report/chapters/chapter5_testing.tex:273` tightens the spacing around Figure 5.6 and above its caption. The chart and its source note fit on printed page 37 with Table 5.14. [Compiled page 37][page-37]
- `report/chapters/chapter5_testing.tex:315` adds the clarification that the archived offset-0 Mirai: UDP record in Table 5.15 differs from the Mirai: Scan capture in Figure 5.8. Section 5.3 already explains that distinction. [Attack screenshot][attack-screenshot] · [Archived selection][selection] · [Archived attack response][attack-response]

## Verification

- `shap_importance.json` reports 100 importance rows. The 100 records in `verification.json` under `importance_predictions` have distinct row indices and nine distinct `class_id` values: 0, 1, 2, 3, 6, 7, 8, 9 and 10. The counts for Gafgyt TCP (ID 4) and Gafgyt UDP (ID 5) are both zero. [shap_importance.json][importance] · [verification.json][bundle-verification] · [Bundle label map][labels]
- In `verification.json`, `background_indices` lists 100 distinct rows disjoint from the explanation rows, and `trial_indices` matches the first three explanation rows. Sections 4.2.7 and 5.4.6 and the Table 5.14 caption distinguish the explanation rows from the background rows. The archived counts agree with the reported values. [verification.json][bundle-verification] · [README.md][shap-readme]
- Recompiled `report/main.tex` to regenerate the contents and both lists. Checked the titles, printed page numbers and link destinations for all 26 table entries and 11 figure entries. The List of Tables is on printed page x and the List of Figures is on xi. Table 5.14 points to printed page 37 (PDF page 49). [Compiled PDF][pdf]
- Rendered all 60 pages and inspected printed pages 37–39 at full size. Figure 5.6’s source note and the captions and source notes for Figures 5.7 and 5.8 are legible and appear on the same pages as their figures. Both dashboard captions identify the captures as illustrative. [Compiled page 37][page-37] · [Benign screenshot][benign-screenshot] · [Attack screenshot][attack-screenshot]
- The source search found no hits for the flagged terms. The final TeX log had zero overfull boxes or unresolved references and one pre-existing underfull bibliography warning.

## Author confirmations before submission

- Confirm the 7.78 GiB host RAM reported in `README.md` and cited in Table 1.1. [README.md][ram-readme]
- Confirm the approved project plan dates for Table 3.3.
- Confirm the front matter, certificate and declaration with the college.
- Decide whether to recapture the dashboard at filtered-test offsets 2 and 0 so Figures 5.7 and 5.8 correspond to Table 5.15. Keep the “illustrative” labels if using the current captures. [Archived selection][selection]

[pdf]: pdf/EF-IDS_Major_Project_Report.pdf
[page-37]: pdf/EF-IDS_Major_Project_Report.pdf#page=49
[ram-readme]: ../README.md#L301
[shap-readme]: ../README.md#explainer-comparison-and-importance
[importance]: ../runs/nbaiot_dedup_raw32_federated/bundle/shap_importance.json
[bundle-verification]: ../runs/nbaiot_dedup_raw32_federated/bundle/verification.json
[labels]: ../runs/nbaiot_dedup_raw32_federated/bundle/label_map.json
[http-summary]: ../VERIFICATION.md#live-dashboard
[selection]: ../runs/step10_verify_20261129_145227_06787c/http/selection.json
[benign-response]: ../runs/step10_verify_20261129_145227_06787c/http/benign.response.json
[attack-response]: ../runs/step10_verify_20261129_145227_06787c/http/attack.response.json
[benign-screenshot]: ../report/figures/dashboard_normal.png
[attack-screenshot]: ../report/figures/dashboard_attack.png
