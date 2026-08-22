#!/bin/bash

# Puzzle Pipeline — runs pass1, pass2, pass3 sequentially
# Run with: bash run_pipeline.sh
# Output is logged to pipeline.log and also shown in terminal

LOG="pipeline.log"
echo "Pipeline started at $(date)" | tee -a $LOG

echo "" | tee -a $LOG
echo "======================================" | tee -a $LOG
echo "PASS 1 — starting at $(date)" | tee -a $LOG
echo "======================================" | tee -a $LOG
python3 -u pass1.py 2>&1 | tee -a $LOG

if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "Pass 1 failed — stopping pipeline" | tee -a $LOG
    exit 1
fi

echo "" | tee -a $LOG
echo "======================================" | tee -a $LOG
echo "PASS 2 — starting at $(date)" | tee -a $LOG
echo "======================================" | tee -a $LOG
python3 -u pass2.py 2>&1 | tee -a $LOG

if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "Pass 2 failed or halted (may be validation gate) — stopping pipeline" | tee -a $LOG
    echo "Check pipeline.log for the distribution at the point of failure" | tee -a $LOG
    exit 1
fi

echo "" | tee -a $LOG
echo "======================================" | tee -a $LOG
echo "PASS 3 — starting at $(date)" | tee -a $LOG
echo "======================================" | tee -a $LOG
python3 -u pass3.py 2>&1 | tee -a $LOG

if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "Pass 3 failed or halted (may be validation gate) — stopping pipeline" | tee -a $LOG
    echo "Check pipeline.log for the distribution at the point of failure" | tee -a $LOG
    exit 1
fi

echo "" | tee -a $LOG
echo "======================================" | tee -a $LOG
echo "Pipeline complete at $(date)" | tee -a $LOG
echo "======================================" | tee -a $LOG
echo "Next step: python3 embed_p2.py   (P2: canonical + causal vectors)" | tee -a $LOG
echo "     then: python3 embed_p3.py --null-only   (P3 vector, paginated)" | tee -a $LOG
