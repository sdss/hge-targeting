#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p grid
run_b() {
  grep " $1 " grid.txt | while read l b dlo dhi; do
    [ -s grid/g_${l}_${b}.txt ] && grep -q "TILE_nish_spbox" grid/g_${l}_${b}.txt && continue
    ssh -o BatchMode=yes -o ConnectTimeout=20 utah "/uufs/chpc.utah.edu/common/home/sdss50/software/pkg/miniconda/3.12.4_target_selection/bin/python3 - $l $b 0.75 $dlo $dhi" < "$HERE/rc_broad.py" 2>&1 | grep -v -E '^\s*[0-9]+\)|Modulefiles|FETCH_HEAD' > grid/g_${l}_${b}.txt
  done
}
run_b -1 & run_b 0 & run_b 1 & wait
echo "done: $(grep -l TILE_nish_spbox grid/g_*.txt | wc -l) / $(wc -l < grid.txt)"
grep -L TILE_nish_spbox grid/g_*.txt | head
