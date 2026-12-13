#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p jgrid
run_b() {
  grep " $1 " grid.txt | while read l b dlo dhi; do
    [ -s jgrid/j_${l}_${b}.txt ] && grep -qE "JHRES.*nish jkit med" jgrid/j_${l}_${b}.txt && continue
    ssh -o BatchMode=yes -o ConnectTimeout=20 utah "/uufs/chpc.utah.edu/common/home/sdss50/software/pkg/miniconda/3.12.4_target_selection/bin/python3 - $l $b 0.75 $dlo $dhi" < "$HERE/rc_jh.py" 2>&1 | grep -v -E '^\s*[0-9]+\)|Modulefiles|FETCH_HEAD' > jgrid/j_${l}_${b}.txt
  done
}
run_b -1 & run_b 0 & run_b 1 & wait
echo "done: $(grep -lE "JHIT.*nish" jgrid/j_*.txt | wc -l) / $(wc -l < grid.txt)"
grep -LE "JHIT.*nish" jgrid/j_*.txt | head
