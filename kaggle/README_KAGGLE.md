# Running VEXOR Pretraining on Kaggle (1.5B Tokens)

Follow these steps to run VEXOR's 1.5B-token pretraining across Kaggle's free GPU sessions (~8.5 hours per session):

1. **Upload the tokenizer (recommended):**
   - On Kaggle, go to **Datasets -> New Dataset**.
   - Upload `tokenizer/vexor.json` from this repo.
   - Name the dataset **`vexor-tokenizer`** so Kaggle mounts it at `/kaggle/input/vexor-tokenizer/vexor.json`.
   - *(If you skip this step, the notebook will automatically train a new tokenizer from the downloaded shards.)*

2. **Create a Kaggle Notebook:**
   - Go to **Code -> New Notebook**.
   - Click **File -> Import Notebook** and upload `kaggle/vexor_pretrain.ipynb`.

3. **Configure Notebook Settings (right sidebar):**
   - **Accelerator:** select **GPU T4 x2** (recommended) or **GPU P100**.
   - **Internet:** toggle **ON** (needed to clone the GitHub repo and download FineWeb-Edu).
   - **Input / Add Data:** attach your **`vexor-tokenizer`** dataset.

4. **Start the run:**
   - Click **Save Version -> Save & Run All (Commit)** so the notebook runs unattended in the background.
   - It will clone the repo, pick `bf16` or `fp16` automatically, download 1.5B tokens of FineWeb-Edu (falling back to `hf-mirror.com` if needed), tokenize the data, run a 2-minute speed probe, save checkpoints every 30 minutes to `/kaggle/working/out/ckpt.pt`, and stop cleanly at 8.5 hours (before Kaggle's 9-hour timeout).

5. **Save the checkpoint after the session ends:**
   - Open the finished notebook's **Output** tab and download `out/ckpt.pt` (optionally also download `out/log.csv` and `out/val_log.csv`).
   - Go to **Datasets -> New Dataset**, upload `ckpt.pt`, and name it **`vexor-ckpt`** (so it mounts at `/kaggle/input/vexor-ckpt/ckpt.pt`).
   - *(For later sessions, open the existing `vexor-ckpt` dataset and click **New Version** to replace `ckpt.pt` with the newest checkpoint.)*

6. **Resume in the next session:**
   - Open your Kaggle notebook, attach **`vexor-ckpt`** (alongside `vexor-tokenizer`) under **Input / Add Data**, and click **Save Version -> Save & Run All (Commit)** again.
   - The notebook automatically detects `/kaggle/input/vexor-ckpt/ckpt.pt`, copies it into `/kaggle/working/out/`, and passes `--resume` to `train.py`.

7. **Repeat until 1.5B tokens complete:**
   - Repeat steps 5 and 6 until the final summary prints `1,500,000,000` tokens (`100.00%`).
