### Codebooks (per corpus and run)

| corpus | run | seed | sample docs | sample tokens | estimated tokens | centroids | codec sha256 | sample rows sha256 | vs published codec |
|---|---|---|---|---|---|---|---|---|---|
| nq | 1 | 20260915 | 26200 | 2418173 | 247490592.29 | 131072 | fcd8ea0f9a3c | 218a5332158e | identical |
| nq | 2 | 20260916 | 26200 | 2411404 | 246797811.49 | 131072 | 803f5d4008bd | 12dafbda1acb | n/a |
| nq | 3 | 20260917 | 26200 | 2424936 | 248182759.01 | 131072 | e942290a35f3 | 347930152fd0 | n/a |
| climate-fever | 1 | 20260915 | 37237 | 3510762 | 510684772.51 | 262144 | 5643cbfce62c | 25c466899923 | identical |
| climate-fever | 2 | 20260916 | 37237 | 3495664 | 508488577.30 | 262144 | 4c26e2a2ab5b | 4a154a483cba | n/a |
| climate-fever | 3 | 20260917 | 37237 | 3499605 | 509061845.63 | 262144 | 786d2c46dcb9 | b52c4b0ba11f | n/a |
| fever | 1 | 20260915 | 37237 | 3481880 | 506481182.37 | 262144 | 49292f8152d9 | b48cbb2f03e8 | identical |
| fever | 2 | 20260916 | 37237 | 3489571 | 507599930.51 | 262144 | c223962b0c84 | cd5272a0fd6b | n/a |
| fever | 3 | 20260917 | 37237 | 3486972 | 507221874.80 | 262144 | 6e51879c0215 | 17093aef5f22 | n/a |
| hotpotqa | 1 | 20260915 | 36602 | 2165827 | 309668467.52 | 262144 | 13115b014ef5 | 851e9fdde1a6 | identical |
| hotpotqa | 2 | 20260916 | 36602 | 2168094 | 309992601.63 | 262144 | c23a46a9848b | 0f00df250808 | n/a |
| hotpotqa | 3 | 20260917 | 36602 | 2184791 | 312379927.31 | 262144 | e40b649e2917 | f889de4cdcac | n/a |
| dbpedia | 1 | 20260915 | 34449 | 2217254 | 298383598.89 | 262144 | a3e63b3b8bd1 | 4174ad04e5bb | identical |
| dbpedia | 2 | 20260916 | 34449 | 2212803 | 297784612.31 | 262144 | 8221e47165db | eca96c90974d | n/a |
| dbpedia | 3 | 20260917 | 34449 | 2223077 | 299167220.30 | 262144 | ddc69fc22176 | ee36d7d00708 | n/a |
| msmarco | 1 | 20260915 | 47576 | 3214951 | 597486709.59 | 262144 | 03fbbb1860a5 | f2f5138671d4 | identical |
| msmarco | 2 | 20260916 | 47576 | 3213236 | 597167983.21 | 262144 | bf0fd70160d8 | c8b272456175 | n/a |
| msmarco | 3 | 20260917 | 47576 | 3218426 | 598132525.45 | 262144 | 9e6e9718f7cb | bee5a73aece4 | n/a |

### Finalized indexes (per corpus and run)

| corpus | run | tokens | published tokens | cells | max cell tokens | empty cells | vs published chunks |
|---|---|---|---|---|---|---|---|
| nq | 1 | 248073752 | 248073752 | 131072 | 29240 | 0 | 328/328 byte-identical |
| nq | 2 | 248073752 | 248073752 | 131072 | 37955 | 0 | doclens/doc_ids equal every chunk |
| nq | 3 | 248073752 | 248073752 | 131072 | 46929 | 0 | doclens/doc_ids equal every chunk |
| climate-fever | 1 | 507785258 | 507785258 | 262144 | 45551 | 0 | 662/662 byte-identical |
| climate-fever | 2 | 507785258 | 507785258 | 262144 | 34321 | 0 | doclens/doc_ids equal every chunk |
| climate-fever | 3 | 507785258 | 507785258 | 262144 | 39044 | 0 | doclens/doc_ids equal every chunk |
| fever | 1 | 507779329 | 507779329 | 262144 | 49085 | 0 | 662/662 byte-identical |
| fever | 2 | 507779329 | 507779329 | 262144 | 38098 | 0 | doclens/doc_ids equal every chunk |
| fever | 3 | 507779329 | 507779329 | 262144 | 39014 | 0 | doclens/doc_ids equal every chunk |
| hotpotqa | 1 | 310687773 | 310687773 | 262144 | 21773 | 0 | 639/639 byte-identical |
| hotpotqa | 2 | 310687773 | 310687773 | 262144 | 23558 | 0 | doclens/doc_ids equal every chunk |
| hotpotqa | 3 | 310687773 | 310687773 | 262144 | 24098 | 0 | doclens/doc_ids equal every chunk |
| dbpedia | 1 | 297587225 | 297587225 | 262144 | 26690 | 0 | 566/566 byte-identical |
| dbpedia | 2 | 297587225 | 297587225 | 262144 | 24649 | 0 | doclens/doc_ids equal every chunk |
| dbpedia | 3 | 297587225 | 297587225 | 262144 | 25578 | 0 | doclens/doc_ids equal every chunk |
| msmarco | 1 | 596847412 | 596847412 | 262144 | 45476 | 0 | 1080/1080 byte-identical |
| msmarco | 2 | 596847412 | 596847412 | 262144 | 57488 | 0 | doclens/doc_ids equal every chunk |
| msmarco | 3 | 596847412 | 596847412 | 262144 | 65491 | 0 | doclens/doc_ids equal every chunk |

### NQ geometry (per run and bit width)

| nbits | run | seed | pages | max pages/cell | cell capacity | fixed_page_batch(2) | Stage-1 buckets | bucket records | dim0 | shape = published | Stage-1 MiB | total R=8192 MiB | total R=256 MiB | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 20260915 | 167142 | 11 | 29240 | 446 | 669 | 842 | 2048 | yes | 339.73 | 4283.87 | 512.87 | PASS |
| 1 | 2 | 20260916 | 167158 | 14 | 37955 | 472 | 708 | 797 | 2048 | yes | 359.53 | 4303.68 | 532.68 | PASS |
| 1 | 3 | 20260917 | 167258 | 18 | 46929 | 481 | 722 | 781 | 2048 | yes | 366.64 | 4310.79 | 539.79 | PASS |
| 2 | 1 | 20260915 | 222472 | 18 | 29240 | 722 | 1083 | 695 | 2048 | yes | 549.96 | 4638.11 | 727.61 | PASS |
| 2 | 2 | 20260916 | 222562 | 24 | 37955 | 769 | 1154 | 666 | 2048 | yes | 586.02 | 4674.16 | 763.66 | PASS |
| 2 | 3 | 20260917 | 222739 | 29 | 46929 | 785 | 1178 | 639 | 2048 | yes | 598.20 | 4686.35 | 775.85 | PASS |

Mean [min, max] over the three runs:

| nbits | pages | fixed_page_batch(2) | Stage-1 buckets | bucket records | Stage-1 MiB | total R=8192 MiB | total R=256 MiB | published Stage-1 / R=8192 / R=256 |
|---|---|---|---|---|---|---|---|---|
| 1 | 167186.0 [167142.0, 167258.0] | 466.3 [446.0, 481.0] | 699.7 [669.0, 722.0] | 806.7 [781.0, 842.0] | 355.30 [339.73, 366.64] | 4299.44 [4283.87, 4310.79] | 528.44 [512.87, 539.79] | 339.73 / 4283.87 / 512.87 |
| 2 | 222591.0 [222472.0, 222739.0] | 758.7 [722.0, 785.0] | 1138.3 [1083.0, 1178.0] | 666.7 [639.0, 695.0] | 578.06 [549.96, 598.20] | 4666.20 [4638.11, 4686.35] | 755.70 [727.61, 775.85] | 549.96 / 4638.11 / 727.61 |

