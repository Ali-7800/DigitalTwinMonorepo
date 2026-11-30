# Exp 3 command sheet. Copy and run one line at a time on SpiRob.
# Copy the reset line between trials. Activate .venv before using it.
python -u -m experiment.exp3_creep_recovery -N 0 -F 1.0
python debug/homingV2.py; python debug/PID_multi.py --terminal
python -u -m experiment.exp3_creep_recovery -N 0 -F 1.0
python debug/homingV2.py; python debug/PID_multi.py --terminal
python -u -m experiment.exp3_creep_recovery -N 0 -F 2.5
python debug/homingV2.py; python debug/PID_multi.py --terminal
python -u -m experiment.exp3_creep_recovery -N 0 -F 2.5
