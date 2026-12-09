#On Kaggle: trains the RL and SFT models, evaluates all three models on the same test problems, collects the results, 
#and makes the plots/tables.
 
set -e

python train_grpo.py                                                  
python train_sft.py                                                   

python eval_gsm8k.py --tag base                                       
python eval_gsm8k.py --tag sft --adapter /kaggle/working/sft_run
python eval_gsm8k.py --tag rl  --adapter /kaggle/working/rl_run

mkdir -p results
cp /kaggle/working/base_summary.json /kaggle/working/sft_summary.json /kaggle/working/rl_summary.json results/
cp /kaggle/working/rl_run/log_history.json  results/rl_log_history.json
cp /kaggle/working/sft_run/log_history.json results/sft_log_history.json

python results_plot.py