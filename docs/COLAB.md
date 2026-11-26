# Running the project: Colab, Kaggle or your laptop

Everything runs on a **free Colab T4 GPU** (16 GB). Kaggle's free weekly GPU hours are the
backup machine. Data work, tests and the tables script run fine on a laptop without a GPU.

## 1. One-time setup (each member)

### a. Make the shared Drive folder reachable at the same path for everyone
Member 1 creates `P12-data` and shares it. A shared folder appears under **Shared with me**,
which Colab cannot open by a fixed path. So each member does this once:

1. Open Google Drive → **Shared with me** → right-click `P12-data` → **Organize → Add shortcut**
   → choose **My Drive**.
2. It now appears at `/content/drive/MyDrive/P12-data` in Colab, which is the default
   `data_root` in `configs/paths.yaml`.

### b. GitHub token for Colab
See [CONTRIBUTING.md](../CONTRIBUTING.md#working-from-colab): a fine-grained token limited to
this repository, saved as `GH_TOKEN` in Colab **Secrets** (the key icon). Never paste it in a cell.

### c. The downloads (Members 1 and 2, once, Thu Nov 26)
Three public downloads go into `P12-data/raw/` ([DATASETS.md](DATASETS.md) has the links):

| Download | Unzip or save to (path name) |
|---|---|
| FoodData Central → "SR Legacy April 2018 (CSV)" | `raw/usda_sr_legacy/` (`usda_raw_dir`) |
| FoodData Central → "FNDDS 2021-2023 (CSV)" | `raw/fndds_2021_2023/` (`fndds_raw_dir`) |
| ARS FNDDS 2021–2023 page → "Ingredient Nutrient Values" | `raw/fndds_ars/ingredient_nutrient_values.xlsx` (`fndds_ingredient_values`) |

In Colab you can `!wget` the link copied from the download page straight into the Drive
folder, then `!unzip -q` it there. Keep the zip's own folder structure; script 01 finds the
CSVs inside. Then `python scripts/00_check_env.py` shows OK for each.

## 2. Start of every Colab session

```python
# Cell 1: Drive, code, install (about 1-2 minutes)
from google.colab import drive, userdata
drive.mount('/content/drive')
token = userdata.get('GH_TOKEN')
!git clone -q https://{token}@github.com/amen6/ML_project_cmps_364.git /content/repo
%cd /content/repo
!git config user.name "Your Name" && git config user.email "you@example.com"
!pip install -q -e ".[gnn,llm,dev]"      # pick the extras your role needs (see below)

# Cell 2: make `import foodkg` work in THIS notebook without restarting
import sys; sys.path.insert(0, "/content/repo/src")

# Cell 3: check everything
!python scripts/00_check_env.py
```

**Why cell 2?** `pip install -e .` registers the package for *new* Python processes. The
notebook's own Python started before the install, so `import foodkg` fails there until you
restart the runtime. `!python scripts/...` commands are new processes and work without it.

**Which extras?** Everyone: `dev`. Member 2: `gnn,llm` (llm brings sentence-transformers for
node features). Member 3: `llm`. Member 4: `llm,eval`. Member 1: `llm` (extraction), `demo`
in phase 3. All: `pip install -r requirements.txt`.

**Branch before you work:** `!git checkout -b m1/short-topic` (see CONTRIBUTING.md).

## 3. Rules that save you from losing work

- **Colab deletes its disk when the session ends.** Code: commit and push before you close.
  Data and checkpoints: write them through `foodkg.config.path(...)`, which points at Drive.
- **Checkpoint every 10 epochs** (from `configs/m1.yaml: checkpoint_every`) and support `--resume`:

```python
import torch
from foodkg.config import path

ckpt = path("m1_model", seed=args.seed, mkdir=True)
start = 0
if args.resume and ckpt.exists():
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state["state_dict"])
    optimizer.load_state_dict(state["optimizer"])
    start = state["epoch"] + 1
for epoch in range(start, cfg["epochs"]):
    ...
    if epoch % cfg["checkpoint_every"] == 0:
        torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch, "config": cfg}, ckpt)
```

- **Set every seed** at the start of a run (`random`, `numpy`, `torch`, `torch.cuda`): each
  model runs with seeds 0, 1, 2.
- **The LLM cache lives on Drive** (`llm_cache`), so a rerun after a timeout costs nothing.

## 4. GPU notes

- Qwen2.5-7B-Instruct in 4-bit (bitsandbytes) needs about 5–6 GB; batched generation fits on
  a T4. If you run out of memory, lower `batch_size` in `configs/llm.yaml`.
- Don't load the LLM and train M1 in the same session: one job per session.
- vLLM installs its own torch version: only try it in a **separate** session (Member 4, Thu Nov 26).
- Colab free sessions last a few hours and can stop early; Kaggle gives ~30 GPU hours/week:
  use it for long runs (seeds 0–2), with the same Drive-free fallback: set
  `FOODKG_DATA_ROOT=/kaggle/working/p12-data` and copy inputs in as a Kaggle dataset.

## 5. On your laptop (no GPU needed for data work, tests and tables)

```bash
git clone https://github.com/amen6/ML_project_cmps_364.git
cd ML_project_cmps_364
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                               # all tests should pass
```

Point the code at your copy of the data (Google Drive for desktop, or a local folder):

```bash
export FOODKG_DATA_ROOT="$HOME/Google Drive/My Drive/P12-data"     # macOS/Linux
setx FOODKG_DATA_ROOT "G:\My Drive\P12-data"                          # Windows (new terminal after)
python scripts/00_check_env.py
```

**Windows:** the repository stores files with LF line endings (`.gitattributes`), so a fresh
clone is clean. If an older clone shows every file as modified but `git diff --ignore-cr-at-eol`
shows nothing, it is only line endings: commit or stash your real work first, then run
`git rm -r --cached -q . && git reset --hard`.
