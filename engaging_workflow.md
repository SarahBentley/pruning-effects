# MIT Engaging Cluster (ORCD) — GPU Workflow Guide

---

## Part 1: One-Time Setup

### 1. Generate an SSH Key on Your Laptop

Open a terminal **on your local machine**:

```bash
ssh-keygen -t ed25519 -C "local-to-engaging"
```

Hit enter through all prompts. Then copy your public key to Engaging:

```bash
ssh-copy-id -i ~/.ssh/id_ed25519.pub YOUR_KERBEROS@orcd-login.mit.edu
```

Approve the Duo push when prompted. This lets your laptop authenticate to both the login node and compute nodes without a password.

---

### 2. Set Up Your Local `~/.ssh/config` for Remote-SSH

Open `~/.ssh/config` on your laptop (create it if it doesn't exist):

```bash
nano ~/.ssh/config
```

Add:

```
Host engaging
    HostName orcd-login.mit.edu
    User YOUR_KERBEROS
    ControlMaster auto
    ControlPath ~/.ssh/%r@%h:%p
    ControlPersist 300s
    ForwardAgent yes
    IdentityFile ~/.ssh/id_ed25519

Host engaging-gpu
    User YOUR_KERBEROS
    HostName PLACEHOLDER
    ProxyJump engaging
    ForwardAgent yes
    IdentityFile ~/.ssh/id_ed25519
```

Replace `YOUR_KERBEROS` with your MIT Kerberos username.

**What this does:**
- `ControlMaster` means Duo only fires **once per 5 minutes of idle** — all subsequent connections reuse the open socket silently.
- `ForwardAgent` passes your SSH key through the jump so you can authenticate to compute nodes.
- `IdentityFile` makes sure the right key is used.
- `engaging-cpu` and `engaging-gpu` route through the login node to reach compute nodes. You'll update `PLACEHOLDER` each session (see daily workflow).

---

### 3. Make Sure Your Key Is Loaded

On your laptop, add your key to the SSH agent so it persists across sessions:

```bash
ssh-add ~/.ssh/id_ed25519
```

---

### 4. Configure Cursor

Install the **Remote - SSH** extension in Cursor. Then open Cursor settings JSON (`Cmd+Shift+P` → "Open User Settings JSON") and add:

```json
"remote.SSH.connectTimeout": 60,
"remote.SSH.maxReconnectionAttempts": 0
```

This gives you enough time to approve Duo and prevents lockouts from Cursor retrying too fast.

---

### 5. Generate an SSH Key on Engaging for GitHub

SSH into the login node:

```bash
ssh engaging   # approve Duo
```

On the login node:

```bash
ssh-keygen -t ed25519 -C "engaging"
cat ~/.ssh/id_ed25519.pub
```

Copy the output and go to **GitHub → Settings → SSH and GPG Keys → New SSH Key** and paste it in.

Test it:

```bash
ssh -T git@github.com
# Expected: Hi YOUR_USERNAME! You've successfully authenticated...
```

Clone your repo (use the SSH URL from the green Code button on GitHub — don't type it manually):

```bash
mkdir ~/repos && cd ~/repos
git clone git@github.com:YOU/YOUR_REPO.git
```

You only do this once. The repo lives on the shared filesystem and is automatically visible from every compute node.

---

### 6. Python on Engaging (Miniforge)

The **default OS Python** on many nodes is old (e.g. 3.6) and will not work with modern `requirements.txt` stacks. Engaging provides a current toolchain through **Miniforge** [modules](https://orcd-docs.mit.edu/software/python/): conda/mamba plus a **Python** that ships with that install (the interpreter in Miniforge’s **`base`** environment).

**What `module load miniforge` does:** It points your shell at ORCD’s Miniforge installation so **`python` / `python3` on your `PATH`** come from that stack—not from `/usr/bin`—along with `conda` / `mamba`. You are **not** installing Python separately; loading the module is enough to get a **usable** interpreter for creating envs.

**Check that it’s the one you expect:**

```bash
module load miniforge          # or: module load miniforge/VERSION — see `module avail miniforge`
which python
python --version
```

If the version is still ancient, something else may be earlier on `PATH` (another module, a different venv, etc.).

**Project environments:** Prefer a **per-repo** environment instead of installing packages into `base`:

- **venv** (matches most repos’ `pip install -r requirements.txt`):

  ```bash
  module load miniforge
  cd ~/repos/yourrepo
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  pip install -r requirements.txt
  ```

- **Conda/mamba** (pick Python explicitly, good for heavy binary deps): `mamba create -n myenv python=3.11 -y`, then `source activate myenv` and use `pip` inside that env as needed.

ORCD asks you **not** to run `conda init bash` / `mamba init bash`; use **`module load miniforge`** each session, then activate your env.

**Jobs and compute nodes:** Put **`module load miniforge`** in the same shell (or batch script) **before** `source .venv/bin/activate` so the venv was created with—and runs with—the intended Python. Login-node activation does not carry over to Slurm jobs automatically.

---

## Part 2: The Daily Workflow

### Every Morning (~1 minute)

You'll use **two terminal windows on your laptop** plus Cursor.

**Terminal 1 — SSH to the login node and request your nodes:**

```bash
ssh engaging        # approve Duo → socket stays open
```

Once on the login node, you can request two GPU nodes for 6 hours as follows:

```bash
salloc -p mit_normal_gpu --gres=gpu:2 -c 8 --mem=48G --time=6:00:00 --no-shell &
```

Then check what nodes you got:

```bash
squeue --me
# JOBID   PARTITION      NAME      USER  ST  TIME  NODES  NODELIST
# 123456  mit_normal     no-shell  you   R   0:05  1      node1234
# 123457  mit_normal_gpu no-shell  you   R   0:05  1      node5678
```

Note the node names in the `NODELIST` column.

**Update your `~/.ssh/config` on your laptop** with the node names:


Update `engaging-gpu` with the node names from `squeue --me`:

```

Host engaging-gpu
    HostName node5678      ← update this
```

Save (`Ctrl+O`, `Ctrl+X`).

**Then open Cursor**, `Cmd+Shift+P` → **Remote-SSH: Connect to Host**:
- `engaging-gpu` → training, running models

That's it. You're in.

```
Terminal 1 (login node)               Terminal 2 (laptop)
────────────────────────              ──────────────────────────
$ ssh engaging                        $ nano ~/.ssh/config
$ salloc ... cpu &                    update engaging-cpu → node1234
$ salloc ... gpu &                    update engaging-gpu → node5678
$ squeue --me                         save and close
  → node1234, node5678
stays open for git/job management

                    Then open Cursor →
            Remote-SSH: engaging-cpu  (editing)
            Remote-SSH: engaging-gpu  (training)
```


### Very Long Jobs: `sbatch`

A batch job hands your script to Slurm and lets it run unattended — Slurm queues it, finds a node, runs it, and saves all output to a file. You don't need to be there at all. Good for overnight or multi-hour runs.

Create `myjob.sh` in your repo:

```bash
#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --job-name=myrun
#SBATCH -G 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00        # up to 24h depending on partition limits
#SBATCH --output=slurm-%j.out  # all output saved here (%j = job ID)

module load miniforge
cd ~/repos/yourrepo
source .venv/bin/activate
python train.py
```

Submit from Terminal 1 (login node):

```bash
sbatch myjob.sh
squeue --me             # check it's queued/running
```

Follow the output live:

```bash
tail -f slurm-JOBID.out
```

For day-to-day work, just run in the Cursor terminal with tmux. Use `sbatch` when you want to fire off a long job and walk away completely.

---

### If Duo Expires

Just re-run in a local terminal:

```bash
ssh engaging
```

Approve Duo again. Your existing Cursor sessions won't drop — the control socket just refreshes.

---

### File Organization on Engaging

Use `/orcd/scratch` for anything large — it's much faster than home for I/O-heavy workloads.


## Help

Email: **orcd-help-engaging@mit.edu**
Docs: **https://orcd-docs.mit.edu**
Web portal (Jupyter, RStudio): **https://engaging-ood.mit.edu**