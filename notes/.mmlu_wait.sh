t0=$SECONDS; L=$(ls -t logs/mmlu_partial_* | head -1)
until grep -q "PARTIAL DONE" $L; do (( SECONDS - t0 > 5400 )) && { echo LIMIT; break; }; sleep 20; done; date; cat $L | grep -vE "Warn|warn" | tail -12 | cut -c1-200
tail -4 $(ls -t logs/mmlu_rerun_* | head -1) | cut -c1-420
