#!/usr/bin/bash
#SBATCH -p medium-96core
#SBATCH -o %u-%x-%A.txt

SKIP_CURRENT=0
PID=""

handle_interrupt() {
    echo
    echo "Skipping current experiment..."
    SKIP_CURRENT=1

    if [[ -n "$PID" ]]; then
        kill -TERM "$PID" 2>/dev/null
    fi
}

trap handle_interrupt SIGINT

EMAIL="fernando.hernandez.1@stonybrook.edu"

run_experiment() {
    local label=$1
    local directory=$2
    local train_script=$3
    local plot_script=$4

    local log="$directory/training_log.txt"
	konsole -e bash -c "tail -f '$log'"
	
    cd "$directory" || return 1

    echo "Starting $label..."

    python3 -u "$train_script" > "$log" 2>&1 &
    PID=$!

    wait "$PID"
    local STATUS=$?

    PID=""

    if (( SKIP_CURRENT )); then
        SKIP_CURRENT=0
        echo "$label skipped."
        return 2
    fi

    if (( STATUS != 0 )); then
        echo "$label failed with exit code $STATUS"
        return "$STATUS"
    fi

    echo "$label training complete."

    python3 "$plot_script" || return 1

    echo -e "Subject: FNO Training\n\n$label complete." |
        msmtp "$EMAIL"
}

cd ~/cosmo || exit 1

run_experiment "NT test" \
    ~/cosmo/norm_test/nt \
    nt_test.py \
    nd_plotter.py
STATUS=$?
(( STATUS == 1 )) && echo "NT test failed; continuing..."

run_experiment "ND test" \
    ~/cosmo/norm_test/nd \
    nd_train.py \
    nd_plotter.py
STATUS=$?
(( STATUS == 1 )) && echo "ND test failed; continuing..."

run_experiment "NDx test" \
    ~/cosmo/norm_test/ndx \
    ndx_train.py \
    ndx_plotter.py
STATUS=$?
(( STATUS == 1 )) && echo "NDx test failed; continuing..."

echo "All training completed."
