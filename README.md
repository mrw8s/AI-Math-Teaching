# AI-Math-Teaching

## About the Project
This project will involve training the Qwen2.5-[0.5B/1.5B]-Instruct model to solve math problems using the GSM8K and MATH data sources. We are testing whether reinforcement learning with rewards (GRPO) can make the model be better at math word problems.

We compare three models (Base, SFT, and RL) on the same problems and ran everything on one free Kaggle T4 GPU.

## Install
You need one GPU with about 16 GB of memory (we used Kaggle Tesla T4). Install the libraries with
```bash
pip install -r requirements.txt
```

## Data
All our data came from the Hugging Face Hub and the scripts download everything from there:

  Dataset: GSM8k. Testing used first 500 test problems (first 200 for sampled pass@k).
  Model: Qwen/Qwen2.5-[0.5B/1.5B]-Instruct model

## How to operate

### Option 1
On Kaggle:
  Open new notebook
  Under "Session Options", Accelerator: GPU T4 x2, Internet: On

then run these cells:
```bash
!git clone https://github.com/mrw8s/AI-Math-Teaching.git
%cd AI-Math-Teaching
!pip install -q -r requirements.txt
!python test_gsm_utils.py
!bash run_all.sh

```
``` run_all.sh ``` runs all the steps need and takes about 2-3 hours.

### Or Option 2: 

### Step 1: Clone the repository
Clone the repository using this command:
```bash
git clone https://github.com/mrw8s/AI-Math-Teaching.git

```
### Step 2: Run training files
Run the train_grpo and train_sft files and make sure the JSON files are saved somewhere.

### Step 3: Run evaluation file
Run the eval_gsm8k file and make sure the JSON files are saved somewhere.

### Step 4: Create plots
Run the results_plot file and observe the results.

## Results and Plots
All the summary and log_history files are saved under a ```results/``` folder and all the plots created get saved under the ```graphs/``` folder.

## Team
[@mrw8s](https://github.com/mrw8s) · [@hholly522](https://github.com/hholly522)
