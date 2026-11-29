# EF-IDS results

Experiment `nbaiot_dedup_raw32`. All test metrics below come from the saved Step 7 evaluations. Fractions are rounded to six decimals for display. Supports and confusion matrices are exact counts.

## Checkpoint selection on validation

| Model | Selected checkpoint | Validation rows | Accuracy | Macro F1 |
| --- | --- | --- | --- | --- |
| Centralized | epoch 48 | 227817 | 0.984948 | 0.834226 |
| Federated global | round 18 | 227817 | 0.916964 | 0.794085 |

Both trainers maximized validation macro F1, keeping the earliest tie. Each client below is its local model after three epochs in round 18, before aggregation. Its scores use the same global cohorts as the centralized and global models.

## Held-out test results

The full cohort contains every frozen test row. The filtered cohort excludes rows whose scaled float32 inputs also occurred in training or validation. Step 7 derived both reports from one prediction per full-test row per model. Macro scores average all 11 classes equally.

| Model | Cohort | Support | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Centralized | Full test | 227819 | 0.984409 | 0.831118 | 0.911811 | 0.843408 |
| Centralized | Filtered test | 227587 | 0.984393 | 0.831118 | 0.911810 | 0.843408 |
| Federated global | Full test | 227819 | 0.917518 | 0.880657 | 0.781979 | 0.788997 |
| Federated global | Filtered test | 227587 | 0.917434 | 0.880657 | 0.781979 | 0.788997 |
| Client 0 | Full test | 227819 | 0.847638 | 0.732169 | 0.676027 | 0.641599 |
| Client 0 | Filtered test | 227587 | 0.847483 | 0.732168 | 0.676027 | 0.641598 |
| Client 1 | Full test | 227819 | 0.918782 | 0.793713 | 0.757630 | 0.753162 |
| Client 1 | Filtered test | 227587 | 0.918699 | 0.793712 | 0.757630 | 0.753162 |
| Client 2 | Full test | 227819 | 0.884347 | 0.678276 | 0.745378 | 0.673645 |
| Client 2 | Filtered test | 227587 | 0.884229 | 0.678275 | 0.745377 | 0.673644 |
| Client 3 | Full test | 227819 | 0.881884 | 0.816641 | 0.795143 | 0.761902 |
| Client 3 | Filtered test | 227587 | 0.881764 | 0.816641 | 0.795143 | 0.761902 |
| Client 4 | Full test | 227819 | 0.940005 | 0.752803 | 0.851343 | 0.722746 |
| Client 4 | Filtered test | 227587 | 0.939944 | 0.752802 | 0.851341 | 0.722745 |

On the full test, the federated model recognized 12,998 of 28,015 Mirai ACK rows (recall 0.463966). It labeled 14,631 of those rows Mirai UDP and 386 Mirai UDPplain. Centralized ACK recall was 0.991469. The full and filtered cohorts each have 10 Gafgyt TCP and 11 Gafgyt UDP examples.

## Per-class results and confusion matrices

Each table of counts has true labels on rows and predicted class IDs on columns. The same ID order applies to all matrices.

| Class ID | Label |
| --- | --- |
| 0 | Benign |
| 1 | Gafgyt: Combo |
| 2 | Gafgyt: Junk |
| 3 | Gafgyt: Scan |
| 4 | Gafgyt: TCP |
| 5 | Gafgyt: UDP |
| 6 | Mirai: ACK |
| 7 | Mirai: Scan |
| 8 | Mirai: SYN |
| 9 | Mirai: UDP |
| 10 | Mirai: UDPplain |

### Centralized

#### Full test

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Benign | 0.998657 | 0.999455 | 0.999056 | 51349 |
| Gafgyt: Combo | 0.948773 | 0.565574 | 0.708690 | 6222 |
| Gafgyt: Junk | 0.518277 | 0.937999 | 0.667652 | 3129 |
| Gafgyt: Scan | 0.996595 | 0.941763 | 0.968404 | 3108 |
| Gafgyt: TCP | 0.375000 | 0.600000 | 0.461538 | 10 |
| Gafgyt: UDP | 0.323529 | 1.000000 | 0.488889 | 11 |
| Mirai: ACK | 0.999029 | 0.991469 | 0.995235 | 28015 |
| Mirai: Scan | 0.992515 | 0.999063 | 0.995778 | 25615 |
| Mirai: SYN | 0.999968 | 0.998455 | 0.999211 | 31712 |
| Mirai: UDP | 0.997897 | 0.998741 | 0.998319 | 55597 |
| Mirai: UDPplain | 0.992060 | 0.997397 | 0.994722 | 23051 |

| True class / predicted ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benign | 51321 | 0 | 0 | 0 | 10 | 18 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Combo | 6 | 3519 | 2697 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Junk | 2 | 190 | 2935 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| Gafgyt: Scan | 27 | 0 | 0 | 2927 | 0 | 3 | 0 | 151 | 0 | 0 | 0 |
| Gafgyt: TCP | 2 | 0 | 0 | 0 | 6 | 2 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: UDP | 0 | 0 | 0 | 0 | 0 | 11 | 0 | 0 | 0 | 0 | 0 |
| Mirai: ACK | 1 | 0 | 0 | 0 | 0 | 0 | 27776 | 0 | 0 | 64 | 174 |
| Mirai: Scan | 15 | 0 | 0 | 9 | 0 | 0 | 0 | 25591 | 0 | 0 | 0 |
| Mirai: SYN | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 42 | 31663 | 0 | 0 |
| Mirai: UDP | 2 | 0 | 31 | 0 | 0 | 0 | 27 | 0 | 0 | 55527 | 10 |
| Mirai: UDPplain | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 53 | 22991 |

#### Filtered test

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Benign | 0.998651 | 0.999452 | 0.999052 | 51117 |
| Gafgyt: Combo | 0.948773 | 0.565574 | 0.708690 | 6222 |
| Gafgyt: Junk | 0.518277 | 0.937999 | 0.667652 | 3129 |
| Gafgyt: Scan | 0.996595 | 0.941763 | 0.968404 | 3108 |
| Gafgyt: TCP | 0.375000 | 0.600000 | 0.461538 | 10 |
| Gafgyt: UDP | 0.323529 | 1.000000 | 0.488889 | 11 |
| Mirai: ACK | 0.999029 | 0.991469 | 0.995235 | 28015 |
| Mirai: Scan | 0.992515 | 0.999063 | 0.995778 | 25615 |
| Mirai: SYN | 0.999968 | 0.998455 | 0.999211 | 31712 |
| Mirai: UDP | 0.997897 | 0.998741 | 0.998319 | 55597 |
| Mirai: UDPplain | 0.992060 | 0.997397 | 0.994722 | 23051 |

| True class / predicted ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benign | 51089 | 0 | 0 | 0 | 10 | 18 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Combo | 6 | 3519 | 2697 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Junk | 2 | 190 | 2935 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| Gafgyt: Scan | 27 | 0 | 0 | 2927 | 0 | 3 | 0 | 151 | 0 | 0 | 0 |
| Gafgyt: TCP | 2 | 0 | 0 | 0 | 6 | 2 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: UDP | 0 | 0 | 0 | 0 | 0 | 11 | 0 | 0 | 0 | 0 | 0 |
| Mirai: ACK | 1 | 0 | 0 | 0 | 0 | 0 | 27776 | 0 | 0 | 64 | 174 |
| Mirai: Scan | 15 | 0 | 0 | 9 | 0 | 0 | 0 | 25591 | 0 | 0 | 0 |
| Mirai: SYN | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 42 | 31663 | 0 | 0 |
| Mirai: UDP | 2 | 0 | 31 | 0 | 0 | 0 | 27 | 0 | 0 | 55527 | 10 |
| Mirai: UDPplain | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 53 | 22991 |

### Federated global

#### Full test

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Benign | 0.998658 | 0.999961 | 0.999309 | 51349 |
| Gafgyt: Combo | 0.779289 | 0.782546 | 0.780914 | 6222 |
| Gafgyt: Junk | 0.564922 | 0.558965 | 0.561928 | 3129 |
| Gafgyt: Scan | 0.956913 | 0.993243 | 0.974740 | 3108 |
| Gafgyt: TCP | 1.000000 | 0.100000 | 0.181818 | 10 |
| Gafgyt: UDP | 0.666667 | 0.727273 | 0.695652 | 11 |
| Mirai: ACK | 0.953422 | 0.463966 | 0.624184 | 28015 |
| Mirai: Scan | 0.999176 | 0.993988 | 0.996575 | 25615 |
| Mirai: SYN | 1.000000 | 0.999054 | 0.999527 | 31712 |
| Mirai: UDP | 0.788456 | 0.986942 | 0.876604 | 55597 |
| Mirai: UDPplain | 0.979727 | 0.995835 | 0.987715 | 23051 |

| True class / predicted ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benign | 51347 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Combo | 6 | 4869 | 1347 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Junk | 2 | 1377 | 1749 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Scan | 19 | 0 | 0 | 3087 | 0 | 1 | 0 | 0 | 0 | 1 | 0 |
| Gafgyt: TCP | 8 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: UDP | 3 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 0 |
| Mirai: ACK | 0 | 0 | 0 | 0 | 0 | 0 | 12998 | 0 | 0 | 14631 | 386 |
| Mirai: Scan | 16 | 0 | 0 | 138 | 0 | 0 | 0 | 25461 | 0 | 0 | 0 |
| Mirai: SYN | 7 | 2 | 0 | 0 | 0 | 0 | 0 | 21 | 31682 | 0 | 0 |
| Mirai: UDP | 2 | 0 | 0 | 0 | 0 | 0 | 635 | 0 | 0 | 54871 | 89 |
| Mirai: UDPplain | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 90 | 22955 |

#### Filtered test

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Benign | 0.998652 | 0.999961 | 0.999306 | 51117 |
| Gafgyt: Combo | 0.779289 | 0.782546 | 0.780914 | 6222 |
| Gafgyt: Junk | 0.564922 | 0.558965 | 0.561928 | 3129 |
| Gafgyt: Scan | 0.956913 | 0.993243 | 0.974740 | 3108 |
| Gafgyt: TCP | 1.000000 | 0.100000 | 0.181818 | 10 |
| Gafgyt: UDP | 0.666667 | 0.727273 | 0.695652 | 11 |
| Mirai: ACK | 0.953422 | 0.463966 | 0.624184 | 28015 |
| Mirai: Scan | 0.999176 | 0.993988 | 0.996575 | 25615 |
| Mirai: SYN | 1.000000 | 0.999054 | 0.999527 | 31712 |
| Mirai: UDP | 0.788456 | 0.986942 | 0.876604 | 55597 |
| Mirai: UDPplain | 0.979727 | 0.995835 | 0.987715 | 23051 |

| True class / predicted ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benign | 51115 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Combo | 6 | 4869 | 1347 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Junk | 2 | 1377 | 1749 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Scan | 19 | 0 | 0 | 3087 | 0 | 1 | 0 | 0 | 0 | 1 | 0 |
| Gafgyt: TCP | 8 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: UDP | 3 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 0 |
| Mirai: ACK | 0 | 0 | 0 | 0 | 0 | 0 | 12998 | 0 | 0 | 14631 | 386 |
| Mirai: Scan | 16 | 0 | 0 | 138 | 0 | 0 | 0 | 25461 | 0 | 0 | 0 |
| Mirai: SYN | 7 | 2 | 0 | 0 | 0 | 0 | 0 | 21 | 31682 | 0 | 0 |
| Mirai: UDP | 2 | 0 | 0 | 0 | 0 | 0 | 635 | 0 | 0 | 54871 | 89 |
| Mirai: UDPplain | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 90 | 22955 |

### Client 0

#### Full test

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Benign | 0.998561 | 0.999864 | 0.999212 | 51349 |
| Gafgyt: Combo | 0.670478 | 0.999036 | 0.802427 | 6222 |
| Gafgyt: Junk | 1.000000 | 0.028763 | 0.055918 | 3129 |
| Gafgyt: Scan | 0.953130 | 0.994530 | 0.973390 | 3108 |
| Gafgyt: TCP | 0.000000 | 0.000000 | 0.000000 | 10 |
| Gafgyt: UDP | 0.000000 | 0.000000 | 0.000000 | 11 |
| Mirai: ACK | 0.478416 | 0.992540 | 0.645630 | 28015 |
| Mirai: Scan | 0.997179 | 0.993480 | 0.995326 | 25615 |
| Mirai: SYN | 1.000000 | 0.996878 | 0.998437 | 31712 |
| Mirai: UDP | 1.000000 | 0.445869 | 0.616749 | 55597 |
| Mirai: UDPplain | 0.956095 | 0.985337 | 0.970496 | 23051 |

| True class / predicted ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benign | 51342 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 6 |
| Gafgyt: Combo | 6 | 6216 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Junk | 2 | 3036 | 90 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Scan | 17 | 0 | 0 | 3091 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: TCP | 9 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| Gafgyt: UDP | 9 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| Mirai: ACK | 0 | 0 | 0 | 0 | 0 | 0 | 27806 | 0 | 0 | 0 | 209 |
| Mirai: Scan | 17 | 0 | 0 | 150 | 0 | 0 | 0 | 25448 | 0 | 0 | 0 |
| Mirai: SYN | 7 | 19 | 0 | 1 | 0 | 0 | 0 | 72 | 31613 | 0 | 0 |
| Mirai: UDP | 2 | 0 | 0 | 0 | 0 | 0 | 29979 | 0 | 0 | 24789 | 827 |
| Mirai: UDPplain | 5 | 0 | 0 | 0 | 0 | 0 | 333 | 0 | 0 | 0 | 22713 |

#### Filtered test

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Benign | 0.998554 | 0.999863 | 0.999208 | 51117 |
| Gafgyt: Combo | 0.670478 | 0.999036 | 0.802427 | 6222 |
| Gafgyt: Junk | 1.000000 | 0.028763 | 0.055918 | 3129 |
| Gafgyt: Scan | 0.953130 | 0.994530 | 0.973390 | 3108 |
| Gafgyt: TCP | 0.000000 | 0.000000 | 0.000000 | 10 |
| Gafgyt: UDP | 0.000000 | 0.000000 | 0.000000 | 11 |
| Mirai: ACK | 0.478416 | 0.992540 | 0.645630 | 28015 |
| Mirai: Scan | 0.997179 | 0.993480 | 0.995326 | 25615 |
| Mirai: SYN | 1.000000 | 0.996878 | 0.998437 | 31712 |
| Mirai: UDP | 1.000000 | 0.445869 | 0.616749 | 55597 |
| Mirai: UDPplain | 0.956095 | 0.985337 | 0.970496 | 23051 |

| True class / predicted ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benign | 51110 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 6 |
| Gafgyt: Combo | 6 | 6216 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Junk | 2 | 3036 | 90 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Scan | 17 | 0 | 0 | 3091 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: TCP | 9 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| Gafgyt: UDP | 9 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| Mirai: ACK | 0 | 0 | 0 | 0 | 0 | 0 | 27806 | 0 | 0 | 0 | 209 |
| Mirai: Scan | 17 | 0 | 0 | 150 | 0 | 0 | 0 | 25448 | 0 | 0 | 0 |
| Mirai: SYN | 7 | 19 | 0 | 1 | 0 | 0 | 0 | 72 | 31613 | 0 | 0 |
| Mirai: UDP | 2 | 0 | 0 | 0 | 0 | 0 | 29979 | 0 | 0 | 24789 | 827 |
| Mirai: UDPplain | 5 | 0 | 0 | 0 | 0 | 0 | 333 | 0 | 0 | 0 | 22713 |

### Client 1

#### Full test

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Benign | 0.998619 | 0.999883 | 0.999251 | 51349 |
| Gafgyt: Combo | 0.959599 | 0.522983 | 0.677000 | 6222 |
| Gafgyt: Junk | 0.501174 | 0.955257 | 0.657429 | 3129 |
| Gafgyt: Scan | 0.955487 | 0.994530 | 0.974618 | 3108 |
| Gafgyt: TCP | 0.000000 | 0.000000 | 0.000000 | 10 |
| Gafgyt: UDP | 0.750000 | 0.272727 | 0.400000 | 11 |
| Mirai: ACK | 0.741837 | 0.735535 | 0.738672 | 28015 |
| Mirai: Scan | 0.999882 | 0.994144 | 0.997005 | 25615 |
| Mirai: SYN | 0.999968 | 0.999748 | 0.999858 | 31712 |
| Mirai: UDP | 0.876757 | 0.860514 | 0.868560 | 55597 |
| Mirai: UDPplain | 0.947518 | 0.998612 | 0.972394 | 23051 |

| True class / predicted ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benign | 51343 | 0 | 1 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Combo | 2 | 3254 | 2966 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Junk | 1 | 137 | 2989 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| Gafgyt: Scan | 11 | 0 | 4 | 3091 | 0 | 0 | 0 | 2 | 0 | 0 | 0 |
| Gafgyt: TCP | 8 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: UDP | 8 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 |
| Mirai: ACK | 17 | 0 | 1 | 0 | 0 | 0 | 20606 | 0 | 0 | 6698 | 693 |
| Mirai: Scan | 12 | 0 | 0 | 138 | 0 | 0 | 0 | 25465 | 0 | 0 | 0 |
| Mirai: SYN | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 31704 | 0 | 0 |
| Mirai: UDP | 2 | 0 | 0 | 0 | 0 | 0 | 7171 | 0 | 0 | 47842 | 582 |
| Mirai: UDPplain | 3 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 27 | 23019 |

#### Filtered test

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Benign | 0.998613 | 0.999883 | 0.999247 | 51117 |
| Gafgyt: Combo | 0.959599 | 0.522983 | 0.677000 | 6222 |
| Gafgyt: Junk | 0.501174 | 0.955257 | 0.657429 | 3129 |
| Gafgyt: Scan | 0.955487 | 0.994530 | 0.974618 | 3108 |
| Gafgyt: TCP | 0.000000 | 0.000000 | 0.000000 | 10 |
| Gafgyt: UDP | 0.750000 | 0.272727 | 0.400000 | 11 |
| Mirai: ACK | 0.741837 | 0.735535 | 0.738672 | 28015 |
| Mirai: Scan | 0.999882 | 0.994144 | 0.997005 | 25615 |
| Mirai: SYN | 0.999968 | 0.999748 | 0.999858 | 31712 |
| Mirai: UDP | 0.876757 | 0.860514 | 0.868560 | 55597 |
| Mirai: UDPplain | 0.947518 | 0.998612 | 0.972394 | 23051 |

| True class / predicted ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benign | 51111 | 0 | 1 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Combo | 2 | 3254 | 2966 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Junk | 1 | 137 | 2989 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| Gafgyt: Scan | 11 | 0 | 4 | 3091 | 0 | 0 | 0 | 2 | 0 | 0 | 0 |
| Gafgyt: TCP | 8 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: UDP | 8 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 |
| Mirai: ACK | 17 | 0 | 1 | 0 | 0 | 0 | 20606 | 0 | 0 | 6698 | 693 |
| Mirai: Scan | 12 | 0 | 0 | 138 | 0 | 0 | 0 | 25465 | 0 | 0 | 0 |
| Mirai: SYN | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 31704 | 0 | 0 |
| Mirai: UDP | 2 | 0 | 0 | 0 | 0 | 0 | 7171 | 0 | 0 | 47842 | 582 |
| Mirai: UDPplain | 3 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 27 | 23019 |

### Client 2

#### Full test

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Benign | 0.997628 | 0.999279 | 0.998453 | 51349 |
| Gafgyt: Combo | 0.652461 | 0.999036 | 0.789383 | 6222 |
| Gafgyt: Junk | 0.000000 | 0.000000 | 0.000000 | 3129 |
| Gafgyt: Scan | 0.954702 | 0.983269 | 0.968775 | 3108 |
| Gafgyt: TCP | 0.090909 | 0.200000 | 0.125000 | 10 |
| Gafgyt: UDP | 0.230769 | 0.818182 | 0.360000 | 11 |
| Mirai: ACK | 0.896129 | 0.252829 | 0.394387 | 28015 |
| Mirai: Scan | 0.991277 | 0.993715 | 0.992494 | 25615 |
| Mirai: SYN | 1.000000 | 0.986850 | 0.993382 | 31712 |
| Mirai: UDP | 0.735899 | 0.974801 | 0.838668 | 55597 |
| Mirai: UDPplain | 0.911259 | 0.991193 | 0.949547 | 23051 |

| True class / predicted ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benign | 51312 | 0 | 0 | 0 | 20 | 17 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Combo | 6 | 6216 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Junk | 2 | 3126 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Scan | 46 | 0 | 0 | 3056 | 0 | 6 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: TCP | 1 | 0 | 0 | 0 | 2 | 7 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: UDP | 2 | 0 | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 0 |
| Mirai: ACK | 31 | 0 | 0 | 0 | 0 | 0 | 7083 | 0 | 0 | 19258 | 1643 |
| Mirai: Scan | 18 | 0 | 0 | 143 | 0 | 0 | 0 | 25454 | 0 | 0 | 0 |
| Mirai: SYN | 7 | 185 | 0 | 1 | 0 | 0 | 0 | 224 | 31295 | 0 | 0 |
| Mirai: UDP | 2 | 0 | 0 | 0 | 0 | 0 | 817 | 0 | 0 | 54196 | 582 |
| Mirai: UDPplain | 7 | 0 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 192 | 22848 |

#### Filtered test

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Benign | 0.997617 | 0.999276 | 0.998446 | 51117 |
| Gafgyt: Combo | 0.652461 | 0.999036 | 0.789383 | 6222 |
| Gafgyt: Junk | 0.000000 | 0.000000 | 0.000000 | 3129 |
| Gafgyt: Scan | 0.954702 | 0.983269 | 0.968775 | 3108 |
| Gafgyt: TCP | 0.090909 | 0.200000 | 0.125000 | 10 |
| Gafgyt: UDP | 0.230769 | 0.818182 | 0.360000 | 11 |
| Mirai: ACK | 0.896129 | 0.252829 | 0.394387 | 28015 |
| Mirai: Scan | 0.991277 | 0.993715 | 0.992494 | 25615 |
| Mirai: SYN | 1.000000 | 0.986850 | 0.993382 | 31712 |
| Mirai: UDP | 0.735899 | 0.974801 | 0.838668 | 55597 |
| Mirai: UDPplain | 0.911259 | 0.991193 | 0.949547 | 23051 |

| True class / predicted ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benign | 51080 | 0 | 0 | 0 | 20 | 17 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Combo | 6 | 6216 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Junk | 2 | 3126 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: Scan | 46 | 0 | 0 | 3056 | 0 | 6 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: TCP | 1 | 0 | 0 | 0 | 2 | 7 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: UDP | 2 | 0 | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 0 |
| Mirai: ACK | 31 | 0 | 0 | 0 | 0 | 0 | 7083 | 0 | 0 | 19258 | 1643 |
| Mirai: Scan | 18 | 0 | 0 | 143 | 0 | 0 | 0 | 25454 | 0 | 0 | 0 |
| Mirai: SYN | 7 | 185 | 0 | 1 | 0 | 0 | 0 | 224 | 31295 | 0 | 0 |
| Mirai: UDP | 2 | 0 | 0 | 0 | 0 | 0 | 817 | 0 | 0 | 54196 | 582 |
| Mirai: UDPplain | 7 | 0 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 192 | 22848 |

### Client 3

#### Full test

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Benign | 0.999065 | 0.999240 | 0.999153 | 51349 |
| Gafgyt: Combo | 1.000000 | 0.337673 | 0.504866 | 6222 |
| Gafgyt: Junk | 0.429691 | 0.999041 | 0.600923 | 3129 |
| Gafgyt: Scan | 0.978053 | 0.989382 | 0.983685 | 3108 |
| Gafgyt: TCP | 0.277778 | 0.500000 | 0.357143 | 10 |
| Gafgyt: UDP | 0.800000 | 0.363636 | 0.500000 | 11 |
| Mirai: ACK | 0.564160 | 0.964198 | 0.711826 | 28015 |
| Mirai: Scan | 0.995168 | 0.996916 | 0.996041 | 25615 |
| Mirai: SYN | 0.999905 | 0.996311 | 0.998105 | 31712 |
| Mirai: UDP | 0.982652 | 0.622516 | 0.762184 | 55597 |
| Mirai: UDPplain | 0.956577 | 0.977658 | 0.967003 | 23051 |

| True class / predicted ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benign | 51310 | 0 | 25 | 1 | 8 | 1 | 3 | 0 | 0 | 0 | 1 |
| Gafgyt: Combo | 3 | 2101 | 4115 | 0 | 0 | 0 | 0 | 1 | 2 | 0 | 0 |
| Gafgyt: Junk | 1 | 0 | 3126 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| Gafgyt: Scan | 18 | 0 | 2 | 3075 | 0 | 0 | 0 | 13 | 0 | 0 | 0 |
| Gafgyt: TCP | 4 | 0 | 1 | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: UDP | 2 | 0 | 0 | 0 | 5 | 4 | 0 | 0 | 0 | 0 | 0 |
| Mirai: ACK | 0 | 0 | 0 | 0 | 0 | 0 | 27012 | 0 | 0 | 461 | 542 |
| Mirai: Scan | 12 | 0 | 0 | 67 | 0 | 0 | 0 | 25536 | 0 | 0 | 0 |
| Mirai: SYN | 3 | 0 | 4 | 0 | 0 | 0 | 0 | 110 | 31595 | 0 | 0 |
| Mirai: UDP | 2 | 0 | 0 | 0 | 0 | 0 | 20505 | 0 | 0 | 34610 | 480 |
| Mirai: UDPplain | 3 | 0 | 2 | 0 | 0 | 0 | 360 | 0 | 0 | 150 | 22536 |

#### Filtered test

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Benign | 0.999061 | 0.999237 | 0.999149 | 51117 |
| Gafgyt: Combo | 1.000000 | 0.337673 | 0.504866 | 6222 |
| Gafgyt: Junk | 0.429691 | 0.999041 | 0.600923 | 3129 |
| Gafgyt: Scan | 0.978053 | 0.989382 | 0.983685 | 3108 |
| Gafgyt: TCP | 0.277778 | 0.500000 | 0.357143 | 10 |
| Gafgyt: UDP | 0.800000 | 0.363636 | 0.500000 | 11 |
| Mirai: ACK | 0.564160 | 0.964198 | 0.711826 | 28015 |
| Mirai: Scan | 0.995168 | 0.996916 | 0.996041 | 25615 |
| Mirai: SYN | 0.999905 | 0.996311 | 0.998105 | 31712 |
| Mirai: UDP | 0.982652 | 0.622516 | 0.762184 | 55597 |
| Mirai: UDPplain | 0.956577 | 0.977658 | 0.967003 | 23051 |

| True class / predicted ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benign | 51078 | 0 | 25 | 1 | 8 | 1 | 3 | 0 | 0 | 0 | 1 |
| Gafgyt: Combo | 3 | 2101 | 4115 | 0 | 0 | 0 | 0 | 1 | 2 | 0 | 0 |
| Gafgyt: Junk | 1 | 0 | 3126 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| Gafgyt: Scan | 18 | 0 | 2 | 3075 | 0 | 0 | 0 | 13 | 0 | 0 | 0 |
| Gafgyt: TCP | 4 | 0 | 1 | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: UDP | 2 | 0 | 0 | 0 | 5 | 4 | 0 | 0 | 0 | 0 | 0 |
| Mirai: ACK | 0 | 0 | 0 | 0 | 0 | 0 | 27012 | 0 | 0 | 461 | 542 |
| Mirai: Scan | 12 | 0 | 0 | 67 | 0 | 0 | 0 | 25536 | 0 | 0 | 0 |
| Mirai: SYN | 3 | 0 | 4 | 0 | 0 | 0 | 0 | 110 | 31595 | 0 | 0 |
| Mirai: UDP | 2 | 0 | 0 | 0 | 0 | 0 | 20505 | 0 | 0 | 34610 | 480 |
| Mirai: UDPplain | 3 | 0 | 2 | 0 | 0 | 0 | 360 | 0 | 0 | 150 | 22536 |

### Client 4

#### Full test

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Benign | 0.999863 | 0.994469 | 0.997159 | 51349 |
| Gafgyt: Combo | 0.679459 | 0.984571 | 0.804043 | 6222 |
| Gafgyt: Junk | 0.724551 | 0.077341 | 0.139763 | 3129 |
| Gafgyt: Scan | 0.891535 | 0.999678 | 0.942515 | 3108 |
| Gafgyt: TCP | 0.133333 | 0.800000 | 0.228571 | 10 |
| Gafgyt: UDP | 0.095238 | 0.909091 | 0.172414 | 11 |
| Mirai: ACK | 0.873701 | 0.789434 | 0.829433 | 28015 |
| Mirai: Scan | 0.999960 | 0.976147 | 0.987910 | 25615 |
| Mirai: SYN | 0.990034 | 0.999306 | 0.994649 | 31712 |
| Mirai: UDP | 0.893205 | 0.998291 | 0.942829 | 55597 |
| Mirai: UDPplain | 0.999948 | 0.836450 | 0.910921 | 23051 |

| True class / predicted ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benign | 51065 | 0 | 2 | 80 | 52 | 94 | 26 | 0 | 0 | 30 | 0 |
| Gafgyt: Combo | 0 | 6126 | 90 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 |
| Gafgyt: Junk | 5 | 2878 | 242 | 2 | 0 | 0 | 0 | 0 | 1 | 1 | 0 |
| Gafgyt: Scan | 1 | 0 | 0 | 3107 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: TCP | 0 | 0 | 0 | 0 | 8 | 0 | 1 | 0 | 0 | 1 | 0 |
| Gafgyt: UDP | 0 | 0 | 0 | 0 | 0 | 10 | 1 | 0 | 0 | 0 | 0 |
| Mirai: ACK | 0 | 0 | 0 | 0 | 0 | 0 | 22116 | 0 | 0 | 5898 | 1 |
| Mirai: Scan | 1 | 0 | 0 | 292 | 0 | 0 | 0 | 25004 | 318 | 0 | 0 |
| Mirai: SYN | 0 | 12 | 0 | 2 | 0 | 0 | 0 | 1 | 31690 | 7 | 0 |
| Mirai: UDP | 0 | 0 | 0 | 2 | 0 | 0 | 93 | 0 | 0 | 55502 | 0 |
| Mirai: UDPplain | 0 | 0 | 0 | 0 | 0 | 1 | 3076 | 0 | 0 | 693 | 19281 |

#### Filtered test

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Benign | 0.999862 | 0.994444 | 0.997146 | 51117 |
| Gafgyt: Combo | 0.679459 | 0.984571 | 0.804043 | 6222 |
| Gafgyt: Junk | 0.724551 | 0.077341 | 0.139763 | 3129 |
| Gafgyt: Scan | 0.891535 | 0.999678 | 0.942515 | 3108 |
| Gafgyt: TCP | 0.133333 | 0.800000 | 0.228571 | 10 |
| Gafgyt: UDP | 0.095238 | 0.909091 | 0.172414 | 11 |
| Mirai: ACK | 0.873701 | 0.789434 | 0.829433 | 28015 |
| Mirai: Scan | 0.999960 | 0.976147 | 0.987910 | 25615 |
| Mirai: SYN | 0.990034 | 0.999306 | 0.994649 | 31712 |
| Mirai: UDP | 0.893205 | 0.998291 | 0.942829 | 55597 |
| Mirai: UDPplain | 0.999948 | 0.836450 | 0.910921 | 23051 |

| True class / predicted ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benign | 50833 | 0 | 2 | 80 | 52 | 94 | 26 | 0 | 0 | 30 | 0 |
| Gafgyt: Combo | 0 | 6126 | 90 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 |
| Gafgyt: Junk | 5 | 2878 | 242 | 2 | 0 | 0 | 0 | 0 | 1 | 1 | 0 |
| Gafgyt: Scan | 1 | 0 | 0 | 3107 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gafgyt: TCP | 0 | 0 | 0 | 0 | 8 | 0 | 1 | 0 | 0 | 1 | 0 |
| Gafgyt: UDP | 0 | 0 | 0 | 0 | 0 | 10 | 1 | 0 | 0 | 0 | 0 |
| Mirai: ACK | 0 | 0 | 0 | 0 | 0 | 0 | 22116 | 0 | 0 | 5898 | 1 |
| Mirai: Scan | 1 | 0 | 0 | 292 | 0 | 0 | 0 | 25004 | 318 | 0 | 0 |
| Mirai: SYN | 0 | 12 | 0 | 2 | 0 | 0 | 0 | 1 | 31690 | 7 | 0 |
| Mirai: UDP | 0 | 0 | 0 | 2 | 0 | 0 | 93 | 0 | 0 | 55502 | 0 |
| Mirai: UDPplain | 0 | 0 | 0 | 0 | 0 | 1 | 3076 | 0 | 0 | 693 | 19281 |

## Sources

[Comparison chart](runs/nbaiot_dedup_raw32_step7_evaluation/comparison/comparison.png) · [Per-class F1 plot](runs/nbaiot_dedup_raw32_step7_evaluation/comparison/per_class_f1.png) · [Validation convergence](runs/nbaiot_dedup_raw32_step7_evaluation/comparison/validation_convergence.png)

| Saved JSON | SHA-256 |
| --- | --- |
| [Frozen selection](configs/evaluation_manifest.json) | `d9c1be19678700c89538762d35daec6d6f299225954e461aa481c33fdf2dfe6d` |
| [centralized test](runs/nbaiot_dedup_raw32_step7_evaluation/centralized/metrics.json) | `5a6d3cc2e0909b0e5e3d13cacafb9060761daf1b4bc13d46cbe7bfd405d0319a` |
| [federated test](runs/nbaiot_dedup_raw32_step7_evaluation/federated/metrics.json) | `9ea170aaeb7ee84763318c591f68d1b34e7458d23a190d1a95ff579f8a74c7dc` |
| [Centralized validation history](runs/nbaiot_dedup_raw32_centralized_baseline_8e5yv5ol/history.json) | `fd7d5fef75d86bbd1419843c354cf80e57116e79e82fa0b4b98286785d15a646` |
| [Federated validation history](runs/nbaiot_dedup_raw32_federated_full/history.json) | `c73cb0482f2894fd18d47a546bb910d2bbaa5057f70fd6b8d160841ed79f8a36` |
