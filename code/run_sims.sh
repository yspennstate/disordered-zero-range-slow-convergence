#!/bin/sh
# Reruns the Monte Carlo of Section 5; two single-threaded jobs at a time.
# Output: data/sim_runs.txt and data/sim_t1000.txt (one line per run). Needs numpy.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=data/sim_runs.txt
: > $out.a; : > $out.b
( for a in "5 11 60000" "40 13 40000" "200 15 20000"; do nice -n 10 python3 code/sim_zrp.py $a >> $out.a; done ) &
( for a in "15 12 60000" "100 14 40000" "400 16 10000"; do nice -n 10 python3 code/sim_zrp.py $a >> $out.b; done ) &
wait
cat $out.a $out.b | sort -t= -k2 -g > $out
rm -f $out.a $out.b
# longest run, narrower window (truncation bound printed in the output line)
nice -n 10 python3 code/sim_zrp.py 1000 17 10000 narrow > data/sim_t1000.txt
