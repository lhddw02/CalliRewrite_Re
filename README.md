# CalliRewrite_Re

**CalliRewrite_Re is a reimplementation and simulation extension of CalliRewrite.** It builds on the code released by Yuxuan Luo, Zekun Wu, and Zhouhui Lian for their ICRA 2024 paper. [Official CalliRewrite repository (LoYuXr/CalliRewrite)](https://github.com/LoYuXr/CalliRewrite) · [Original project page](https://luoprojectpage.github.io/callirewrite/) · [ICRA 2024 paper](https://doi.org/10.1109/ICRA57147.2024.10610332)

This project adds interactive replay of CalliRewrite trajectories on a simulated Franka Panda arm in Viser, with a deformable brush and adjustable ink preview. [Panda replay guide](panda_calligraphy/README.md#verified-callirewrite-replay)

The original method uses an unsupervised image-to-sequence model to extract coarse strokes, then refines them for the chosen writing tool with reinforcement learning. [ICRA 2024 paper](https://doi.org/10.1109/ICRA57147.2024.10610332)

> CalliRewrite is an unsupervised approach enabling low-cost robotic arms to replicate diverse calligraphic glyphs by manipulating different writing tools.

— [Official CalliRewrite README](https://github.com/LoYuXr/CalliRewrite/blob/main/README.md)

![Teaser from the original CalliRewrite project](demo/teaser.png)

## Panda and Viser experiments

See the [experiment results](experiment/README.md) for the CalliRewrite replay verification figures and RoboFab drawing tests. [Download the 30-second Viser demo of 昨](experiment/CalliRewrite_Panda_Viser_demo_30s.mp4).

## Original CalliRewrite release history

- **2024.4.25** Coarse sequence extraction checkpoints released.
- **2024.4.6** CalliRewrite selected as a finalist for the IEEE ICRA Best Paper Award in Service Robotics.
- **2024.2.27** Version 1.0 uploaded.

## Original CalliRewrite code and model setup

The setup below follows the original release. [Upstream setup instructions](https://github.com/LoYuXr/CalliRewrite#how-to-use-our-code-and-model)

Place the released coarse sequence weights in `outputs/snapshot/new_train_phase_1` and `outputs/snapshot/new_train_phase_2` under `seq_extract/`. SAC policies are trained for the chosen input images and writing tools. [Official coarse sequence checkpoints](https://drive.google.com/file/d/1PUghb8WizEOYHYIAdBluwQMbTeRlBqF1/view?usp=sharing)

### 0. Install dependencies
Set up separate environments for coarse sequence extraction and tool-aware finetuning to accommodate their package versions.

1. Navigate to the directory for coarse sequence extraction:
   ```bash
   cd seq_extract
   ```

2. Create a new conda environment using the specified requirements file:
   ```bash
   conda env create -f environment.yml
   ```

3. Activate the newly created environment (optional):
   ```bash
   conda activate calli_ext
   ```
   
4. Navigate to the directory for sequence fine-tuning:
   ```bash
   cd ../rl_finetune
   ```

5. Create another new conda environment using the requirements file for fine-tuning:
   ```bash
   conda env create -f environment.yml
   ```

6. Activate the second newly created environment:
   ```bash
   conda activate callli_rl
   ```
   
7. Follow **modify_env.md** and correct some flaws in the packages (Necessary!):
   

By following these steps, you will have two separate conda environments configured for coarse sequence extraction and sequence fine-tuning, ensuring that the correct dependencies are installed for each task.

### 1. Caliberate your own writing utensil

The original reinforcement learning environment models a **calligraphy brush**, **fude pen**, and **flat tip marker**. You can define a new utensil using the geometry and dynamic properties in `./rl_finetune/Callienv/envs/tools.py` and `./rl_finetune/tool_property/`.


For the original robotic demonstration, the calibration notebook shows how to measure the $r-z$ relationship on a Dobot Magician arm. [Calibration notebook](callibrate/callibrate.ipynb)

### 2. Download pretrained models

### 3. Coarse Sequence Extraction

#### Training
The original authors train in two phases, starting with the QuickDraw dataset. To prepare the extraction environment, run these commands.
   ```bash
   conda activate calli_ext
   cd seq_extract
   ```
Then you can train the two-phase model with your owncollected fine-tuned data:
   ```bash
   bash ./train.sh
   ```

#### Testing with Trained Models
For example, test the model saved in "outputs/snapshot/new_train_phase_2" on images in the "imgs" folder:

 ```bash
 python ./test.py --input imgs --model new_train_phase_2
 ```

### 4. Tool-Aware Finetuning

You can call the function to easily move inferenced sequences along with the images to `./rl_finetune/data/train_data' and `./rl_finetune/data/test_data'. Remember the number of train/test envs must be a divisor of the number of train/test data.
   ```bash
   conda activate calli_rl
   cd ..
   python move_data
   cd rl_finetune
   ```
Then you can have an easy startup:
   ```bash
   bash ./scripts/train_brush.sh
   ```

### 5. Visualization and robotic demonstration

---

## RoboFab Calligraphy Simulator (ISDN5240 Group Project)

The `robofab_sim/` module adds an interactive Viser simulator with a Franka Panda
arm, deformable brush, and Xuan paper canvas. It supports three input modes:

| Mode | Flag | Input |
|------|------|-------|
| Stage 1/2 — built-in chars | _(none)_ | dropdown: yong / yi / ren / zhong / shan |
| Stage 3 — KanjiVG | `--char 福` | any CJK character in KanjiVG database |
| Stage 3 — CalliRewrite | `--npz path.npz` | seq_extract output `.npz` file |

### Quick Start

```bash
# 1. Create Python 3.11 venv and install deps
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python viser yourdfpy robot_descriptions Pillow numpy

# 2. Download KanjiVG data (~30MB, one-time)
bash robofab_sim/data/download_kanjivg.sh

# 3. Run simulator (Stage 1/2 built-in chars)
.venv/bin/python robofab_sim/calligraphy_sim.py

# 4. Run with any CJK character (Stage 3 — KanjiVG)
.venv/bin/python robofab_sim/calligraphy_sim.py --char 福

# 5. Full pipeline: image → CalliRewrite → Viser (one command)
bash infer.sh 福
```

Then open `http://localhost:8080` in a browser (Chrome/Firefox — VS Code's
embedded browser does not support WebGL). Click **Replay Character** to write.

### seq_extract Inference (optional, requires TensorFlow)

```bash
# Separate Python 3.8 + TF 2.10 environment for seq_extract
uv venv seq_extract/.venv --python 3.8
uv pip install --python seq_extract/.venv/bin/python \
    "tensorflow==2.10.0" "opencv-python==4.9.0.80" \
    "tensorflow-io-gcs-filesystem==0.34.0" \
    pillow numpy scipy six matplotlib imageio scikit-image gizeh cairocffi

# Download pretrained weights (244MB) → place in:
#   seq_extract/outputs/snapshot/new_train_phase_1/
#   seq_extract/outputs/snapshot/new_train_phase_2/
# Google Drive: https://drive.google.com/file/d/1PUghb8WizEOYHYIAdBluwQMbTeRlBqF1/view

# Run inference
CUDA_VISIBLE_DEVICES=0 seq_extract/.venv/bin/python seq_extract/test.py \
    --input seq_extract/sample_inputs/yong_dir --model new_train_phase_2

# Feed result into Viser
.venv/bin/python robofab_sim/calligraphy_sim.py \
    --npz seq_extract/outputs/sampling/__new_train_phase_2/seq_data/yong_test.npz
```

## Citation

- **Original source code.** Y. Luo, Z. Wu, and Z. Lian, *CalliRewrite*, 2024. [Official GitHub repository](https://github.com/LoYuXr/CalliRewrite)
- **Original paper.** Y. Luo, Z. Wu, and Z. Lian, “CalliRewrite: Recovering Handwriting Behaviors from Calligraphy Images without Supervision,” in *2024 IEEE International Conference on Robotics and Automation (ICRA)*, 2024, pp. 8671–8678. [IEEE Xplore](https://doi.org/10.1109/ICRA57147.2024.10610332) · [Preprint](https://arxiv.org/abs/2405.15776)

```bibtex
@inproceedings{luo2024callirewrite,
  title = {{CalliRewrite}: Recovering Handwriting Behaviors from Calligraphy Images without Supervision},
  author = {Luo, Yuxuan and Wu, Zekun and Lian, Zhouhui},
  booktitle = {2024 IEEE International Conference on Robotics and Automation (ICRA)},
  year = {2024},
  pages = {8671--8678},
  doi = {10.1109/ICRA57147.2024.10610332}
}
```
