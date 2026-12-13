Notebooks (simulated dataset):
- prediction.ipynb: wildfire spread prediction
- calibration.ipynb: parameter calibration

FireDataForge integration (real fires):
- firedataforge_simulate.py: python firedataforge_simulate.py /path/to/output/<event_id>
- firedataforge_calibration.py: python firedataforge_calibration.py /path/to/output/<event_id> --device cuda:0

Paper reproduction scripts
--------------------------

Timing MPI-CA:
  time mpirun -n 64 python mpica.py --size 50
  time mpirun -n 64 python mpica.py --size 100
  # add --allow-run-as-root when running as root

Timing PyTorchFire:
  time python speedtest.py --size 50 --device cpu
  time python speedtest.py --size 50 --device cuda
  python speedtest.py --size 100 --device cpu
  python speedtest.py --size 100 --device cuda
  python speedtest.py --size 1000 --device cuda

The following scripts require the benchmark dataset in the current directory.

Calibration on simulated dataset (table):
  # Repeat target
  python simulated_tbl.py --mode predict --exp_id s0_0 --params_from_exp True --device cuda:0 --run_name target_s0_0
  # Before
  python simulated_tbl.py --mode predict --exp_id s0_0 --device cuda:0 --run_name before_s0_0
  # Train
  python simulated_tbl.py --mode train --exp_id s0_0 --device cuda:0 --max_epochs 30 --run_name trained_s0_0
  # After
  python simulated_tbl.py --mode predict_from_result --exp_id s0_0 --device cuda:0 --run_name s0_0

Calibration on simulated dataset (figure):
  # Repeat target
  python simulated_fig.py --mode repeat --exp_id Bear_2020 --device cuda:0 --run_name repeat_0_0
  # Before
  python simulated_fig.py --mode predict --exp_id Bear_2020 --p_h 0.15 --steps_update_interval 10 --device cuda:0 --run_name 0_0.15
  # Train
  python simulated_fig.py --mode train --exp_id Bear_2020 --p_h 0.15 --steps_update_interval 10 --max_epochs 30 --device cuda:0 --run_name calibrated_0_0.15
  # After
  python simulated_fig.py --mode predict --exp_id Bear_2020 --a 0.07944133877754211 --c_1 0.1871010810136795 --c_2 0.0030385444406419992 --p_h 0.2542177438735962 --seed 18324160971470526000 --device cuda:0 --run_name after_0_0.15

Calibration on real fire (figure):
  # Before
  python real.py --mode predict --exp_id Bear_2020 --p_h 0.15 --device cuda:0 --run_name real_Bear_2020_0.15_before
  # Train
  python real.py --mode train --exp_id Bear_2020 --p_h 0.15 --max_epochs 30 --device cuda:0 --run_name real_Bear_2020_0.15
  # After
  python real.py --mode predict --exp_id Bear_2020 --a 0 --c_1 0.00200487463735044 --c_2 0.2683422863483429 --p_continue 0.30000001192092896 --p_h 0.20000000298023224 --seed 14381954276780055000 --device cuda:0 --run_name after_Bear_2020_0.15
