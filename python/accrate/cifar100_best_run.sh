#!/bin/bash
# Revision run (reviewer 3, Major 1): the CIFAR-100 replication with the best clear constant each register
# can hold (cnn_accumulate.best_preloads) instead of -round(E E_K).  Not part of the pre-registered protocol.
# exact accumulation has no preload, so its row is copied from the pre-registered run.
cd "$(dirname "$0")"
export ACC_DATASET=cifar100
export ACC_THREADS=8
OUT=cnn100_best_10k.jsonl
rm -f $OUT ${OUT%.jsonl}_[abc].jsonl
grep '"design": "exact"' cnn100_cal_10k.jsonl > $OUT
python cnn_accumulate.py --designs round_5 round_6 round_7 round_8 --n 10000 \
  --compensate calibrated_best --out ${OUT%.jsonl}_a.jsonl > cnn100_best_10k_a.log 2>&1 &
python cnn_accumulate.py --designs trunc_4 trunc_6 trunc_7 evo_add8u_0E2 --n 10000 \
  --compensate calibrated_best --out ${OUT%.jsonl}_b.jsonl > cnn100_best_10k_b.log 2>&1 &
python cnn_accumulate.py --designs evo_add8u_6QU evo_add8u_2LL loa_5 --n 10000 \
  --compensate calibrated_best --out ${OUT%.jsonl}_c.jsonl > cnn100_best_10k_c.log 2>&1 &
wait
cat ${OUT%.jsonl}_a.jsonl ${OUT%.jsonl}_b.jsonl ${OUT%.jsonl}_c.jsonl >> $OUT && rm ${OUT%.jsonl}_[abc].jsonl
C100_RUN=$OUT python cifar100_analysis.py > cnn100_best_analysis.log 2>&1
