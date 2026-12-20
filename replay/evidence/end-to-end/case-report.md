# End-to-end case results

Both repetitions started from the normalized registered case state. Each method used a fresh process for every case, the same case limits and its recorded implementation. Timings include cold process initialization and the OS file cache was not cleared. Peak memory is Windows job commit for the full process tree. Values describe this panel and host.

| Arm | Complete runs | Returned scores | Matching scores | Matching complete decisions | Median completed wall (s) | Median peak commit, all runs (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Analytical | 24/24 | 196 | 196 | 24 | 2.30 | 92.78 |
| Unpartitioned symbolic | 8/24 | 155 | 155 | 8 | 4.78 | 2150.79 |
| Partitioned symbolic | 24/24 | 196 | 196 | 24 | 6.41 | 370.02 |

## Every registered case

For each method, repetitions are shown in order as returned action count, wall seconds and peak committed MiB. Incomplete measurements include the elapsed time under the cutoff.

| Case | Actions | Commodities | Event rows | Analytical | Unpartitioned symbolic | Partitioned symbolic |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 24150220-24132210 | 5 | 5 | 118 | 5/5, 5.03, 93<br>5/5, 2.34, 93 | 5/5, 5.90, 354<br>5/5, 3.79, 355 | 5/5, 3.92, 354<br>5/5, 4.03, 354 |
| 24133220-24201030 | 7 | 5 | 328 | 7/7, 2.07, 93<br>7/7, 2.27, 93 | 5/7 cut, 45.10, 2167<br>5/7 cut, 44.99, 2167 | 7/7, 6.02, 368<br>7/7, 6.33, 369 |
| 57336000-57416010 | 9 | 10 | 1359 | 9/9, 2.38, 93<br>9/9, 2.31, 93 | 6/9 cut, 60.02, 2151<br>5/9 cut, 60.02, 2151 | 9/9, 17.62, 513<br>9/9, 16.93, 508 |
| 51503000-51105010 | 12 | 15 | 432 | 12/12, 2.40, 61<br>12/12, 2.49, 61 | 12/12, 5.55, 349<br>12/12, 5.57, 349 | 12/12, 4.60, 349<br>12/12, 5.90, 349 |
| 75101000-75315110 | 6 | 4 | 156 | 6/6, 2.24, 93<br>6/6, 2.33, 93 | 3/6 cut, 60.01, 2150<br>3/6 cut, 60.02, 2153 | 6/6, 4.26, 372<br>6/6, 5.24, 371 |
| 63115110-63101320 | 7 | 8 | 746 | 7/7, 2.29, 93<br>7/7, 2.29, 93 | 4/7 cut, 60.03, 2151<br>4/7 cut, 60.02, 2151 | 7/7, 20.93, 1486<br>7/7, 20.46, 1638 |
| 57319500-57301505 | 10 | 10 | 1465 | 10/10, 2.35, 93<br>10/10, 2.27, 93 | 9/10 cut, 31.90, 2158<br>9/10 cut, 31.56, 2153 | 10/10, 11.62, 502<br>10/10, 11.58, 484 |
| 13210280-13110210 | 8 | 13 | 863 | 8/8, 2.24, 93<br>8/8, 2.34, 93 | 7/8 cut, 28.99, 2151<br>7/8 cut, 29.43, 2151 | 8/8, 6.49, 356<br>8/8, 6.90, 357 |
| 22101510-22107000 | 4 | 4 | 76 | 4/4, 2.50, 93<br>4/4, 2.24, 93 | 4/4, 3.76, 350<br>4/4, 3.81, 351 | 4/4, 3.76, 354<br>4/4, 3.77, 354 |
| 11211400-11460200 | 8 | 9 | 226 | 8/8, 2.47, 60<br>8/8, 2.30, 61 | 8/8, 4.78, 349<br>8/8, 4.78, 349 | 8/8, 4.67, 348<br>8/8, 4.74, 349 |
| 41420200-41810250 | 10 | 10 | 678 | 10/10, 2.28, 93<br>10/10, 2.27, 93 | 6/10 cut, 60.01, 2161<br>6/10 cut, 60.02, 2150 | 10/10, 11.24, 371<br>10/10, 11.36, 373 |
| 75302020-75315310 | 12 | 10 | 1429 | 12/12, 2.29, 93<br>12/12, 2.30, 93 | 9/12 cut, 60.03, 2151<br>9/12 cut, 60.03, 2151 | 12/12, 11.27, 374<br>12/12, 10.55, 371 |

## Diagnostic checks

- Analytical. all scores matched. Maximum returned absolute error 0 in probability. Maximum conditional loss 0 percentage points among completed runs. 4 near-tie cases completed at least once.
- Unpartitioned symbolic. 13 case timeout, 28 timeout. Maximum returned absolute error 1.05e-11 in probability. Maximum conditional loss 0 percentage points among completed runs. 4 near-tie cases completed at least once.
- Partitioned symbolic. all scores matched. Maximum returned absolute error 1.05e-11 in probability. Maximum conditional loss 0 percentage points among completed runs. 4 near-tie cases completed at least once.
- The symbolic arms matched 183 common event hashes where both had written an encoding, before the partition transform.

## Paired runtime on completed cases

- Partitioned over analytical. 12 cases completed both repetitions in both arms. Median 2.89, range 1.08–9.02.
- Unpartitioned over partitioned. 4 cases completed both repetitions in both arms. Median 1.04, range 1.00–1.22.
- Unpartitioned over analytical. 4 cases completed both repetitions in both arms. Median 1.80, range 1.31–2.27.

The case and action JSON receipts retain thresholds, every timeout, the original scores and both repeats.
