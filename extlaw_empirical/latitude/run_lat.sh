#!/bin/bash
# usage: bash run_lat.sh   (run from a work dir holding grid_lat.txt: lines "l b radius dlo dhi"); 5 tiles at a time over ssh
HERE=$(cd "$(dirname "$0")" && pwd); export HERE
mkdir -p latgrid
one() {
  l=$1; b=$2; r=$3; dlo=$4; dhi=$5; o=latgrid/t_${l}_${b}.txt
  [ -s $o ] && grep -q "^LBOX .* nish " $o && exit 0
  ssh -o BatchMode=yes -o ConnectTimeout=20 utah "/uufs/chpc.utah.edu/common/home/sdss50/software/pkg/miniconda/3.12.4_target_selection/bin/python3 - $l $b $r $dlo $dhi" < "$HERE/rc_lat.py" 2>&1 | grep -v -E '^\s*[0-9]+\)|Modulefiles|FETCH_HEAD' > $o
}
export -f one
xargs -P 5 -L 1 bash -c 'one "$@"' _ < grid_lat.txt
echo "done: $(grep -l '^LBOX .* nish ' latgrid/t_*.txt | wc -l) / $(wc -l < grid_lat.txt)"
grep -L '^LBOX .* nish ' latgrid/t_*.txt | head
