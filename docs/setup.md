# Setup: a Python environment on a Linux machine

Do this page before lecture 00. It gets the library and the lectures running on a Linux machine that you reach over SSH, for example a shared research machine at work. It assumes you have never set up Python.

There are two routes, and you need only one:

- **Route A, `venv`.** It uses the Python that is already on the machine and has the fewest steps, so try it first.
- **Route B, Miniconda.** It installs its own Python into your home folder. Use it when the machine's Python is older than 3.11, or when route A fails.

## What you'll be able to do after this page

- Say what a virtual environment is and why every project gets its own.
- Create one with `venv`, or with Miniconda, and install this library into it.
- Tell from the prompt whether an environment is active, and switch it on after each login.
- Update your copy of the project at every login with `git pull`.
- Open the lecture notebooks in the browser on your own computer while the code runs on the Linux machine.
- Delete a broken environment and build it again in a few minutes.

## What you need first

- The address of the Linux machine and your username on it. The person who runs the machine gives you these.
- A terminal on your own computer: Terminal on macOS, PowerShell or Windows Terminal on Windows.
- Nothing else is needed, and no Python knowledge is assumed.

## Start here: the shortest path

If the machine has Python 3.11 or newer, these seven commands are the whole setup. Type them one at a time and wait for each to finish.

```bash
git clone https://github.com/ZainAlSaffi-Dev/systematic.git
cd systematic
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import systematic; print('it works')"
```

| Line | What it does |
|---|---|
| 1 | Copies the project from GitHub into a new folder called `systematic` |
| 2 | Moves into that folder |
| 3 | Creates a virtual environment in a folder called `.venv` |
| 4 | Switches the environment on for this terminal |
| 5 | Updates `pip`, the program that installs packages |
| 6 | Installs this library and everything it needs into the environment, at the versions the lectures were tested with |
| 7 | Checks the install by loading the library |

If the last line prints `it works`, the setup is done. Go to section 7 to open the lectures, and read section 8 for what to type on every later login.

If any line fails, do not carry on to the next one. Sections 1 to 6 explain each line, show what it should print, and say what to do when it does not.

## 1. The terms

**The problem.** The commands above use a dozen words that a first-time user has not met, so each one is defined here once.

| Term | What it is |
|---|---|
| **Terminal** | A window where you type commands as text and read the replies as text |
| **Shell** | The program inside the terminal that reads each line you type and runs it. On Linux it is usually `bash` |
| **Prompt** | The text the shell prints before the place where you type, for example `you@machine:~$`. It ends in a dollar sign. You do not type the prompt |
| **SSH** | A program that opens a shell on another computer over the network. After `ssh`, every command you type runs on the other computer |
| **Remote machine** | The Linux computer you logged in to. Your files, your Python and your environments live there, not on your laptop |
| **Home folder** | Your own folder on the machine, written `~`. You are allowed to create and delete files in it |
| **Python interpreter** | The program called `python` that reads Python code and runs it. A machine can hold several, of different versions |
| **Package** | Python code written by someone else that you install and then `import`, such as pandas |
| **pip** | The program that downloads packages and installs them |
| **Virtual environment** | A folder that holds one Python interpreter and its own set of installed packages, separate from every other environment on the machine |
| **Activate** | To switch an environment on in the current shell, so that `python` and `pip` mean the ones inside that environment |
| **conda** | A program that creates environments and can install Python itself, in any version |

**Why a virtual environment.** The Python that comes with a Linux machine is shared by every user and by the operating system. You are not allowed to install packages into it, and you should not want to, because two projects often need different versions of the same package and one shared set cannot hold both. A virtual environment gives one project its own set, so installing into it changes nothing outside its folder, and deleting the folder removes it completely.

**Nearest related concept:** `venv` and conda both create virtual environments. The similarity is that each produces a folder with its own `python`, its own packages and an activate command, and work inside it looks the same. The difference is that `venv` builds its environment on a Python that is already on the machine, so it cannot give you a newer Python than the machine has. conda downloads Python itself, so it can give you any version, and its install is larger.

## 2. Log in and look at what the machine has

**The problem.** Which route to take depends on the Python the machine already has, and four commands show you what that is.

On your own computer, open a terminal and log in. Replace `username` and `machine-address` with yours.

```bash
ssh username@machine-address
```

The first time, SSH asks whether you trust the machine, and you type `yes`. Then type your password, which does not show on screen while you type it. When the prompt changes to show the machine's name, you are on the remote machine.

Now run these four checks.

```bash
python3 --version
```

```bash
git --version
```

```bash
uname -m
```

```bash
df -h ~
```

**How to read the output.**

- `python3 --version` prints something like `Python 3.11.9`. The library needs **3.11 or newer**, and the install in this guide is tested on Python 3.11, 3.12 and 3.14. If the command is not found, try `python3.11 --version` and `python3.12 --version`, because some machines hold a newer Python under a longer name.
- `git --version` prints a version number. If the command is not found, ask the person who runs the machine to install git.
- `uname -m` prints the processor type, usually `x86_64`. Route B needs it to choose the right download.
- `df -h ~` prints how much disk space your home folder has. The column `Avail` should show at least 2G. An environment for this library takes under 1G.

**Choose the route.**

| What you found | Route |
|---|---|
| Python 3.11 or newer | Route A (section 4) |
| A newer Python under a longer name, such as `python3.12` | Route A, typing that name where the guide says `python3` |
| Python 3.10 or older, or no Python | Route B (section 5) |
| Route A fails at the `venv` step and you cannot get it fixed | Route B (section 5) |
| A Python newer than 3.14, and the install of section 4.3 fails | Route B (section 5), which gives you Python 3.11 |

## 3. Get the code

**The problem.** The project is stored on GitHub, and you need a copy of it on the remote machine.

```bash
cd ~
git clone https://github.com/ZainAlSaffi-Dev/systematic.git
cd systematic
ls
```

**The commands, line by line.**

- `cd ~` moves to your home folder. `cd` means change directory.
- `git clone` followed by an address downloads the whole project into a new folder named after it.
- `cd systematic` moves into that folder. Every later command in this guide is run from here.
- `ls` lists what is in the folder. You should see `notebooks`, `systematic`, `data`, `docs`, `tests` and `pyproject.toml`.

**When it fails.** A message such as `Could not resolve host` or a clone that hangs means the machine cannot reach GitHub, which is common because many work machines are cut off from the internet on purpose. Ask the person who runs the machine how code is brought onto it. The same question covers the package downloads in sections 4 and 5, so ask both at once (see "No internet access" under Common mistakes).

## 4. Route A: an environment with `venv`

**The problem.** Create an environment for this project from the machine's own Python, and install the library into it.

`venv` is a **module**, a file of Python code that can be run or imported, and it ships with Python, so it needs no download.

### 4.1 Create the environment

```bash
python3 -m venv .venv
```

- `python3 -m venv` runs the `venv` module.
- `.venv` is the name of the folder to create. The leading dot hides it from a plain `ls`, and the name is the one most tools look for.

The command prints nothing when it works and takes a few seconds. Check the result with `ls -a`, which lists hidden names too, and you should see a folder called `.venv`.

**When it fails.** On Debian and Ubuntu machines the message `ensurepip is not available` means a system package called `python3-venv` is missing. You cannot install it yourself, so ask the person who runs the machine to install it, or take route B.

### 4.2 Activate it

```bash
source .venv/bin/activate
```

The prompt now starts with `(.venv)`, and that prefix is how you know the environment is active. Confirm it:

```bash
which python
```

The reply ends in `systematic/.venv/bin/python`. Before activation the same command replies with a system path such as `/usr/bin/python`, or with nothing.

Activation lasts for the current shell only, so a new login starts with no environment active and you run the `source` line again (section 8).

### 4.3 Install the library

```bash
python -m pip install --upgrade pip
```

```bash
pip install -r requirements.txt
```

**The commands, line by line.**

- The first line updates `pip` inside the environment. An old `pip` can fail on newer packages.
- `pip install -r requirements.txt` installs everything the lectures need. `-r` tells `pip` to read its instructions from a file, and `requirements.txt` is a file in the project folder that holds two instructions.
- The first instruction is `-c constraints.txt`. A **constraints file** is a list of package names, each with one exact version, such as `pandas==3.1.2`. With it, `pip` installs those versions and no others. These are the versions the lectures were run with, so a lecture gives you the numbers that are printed on the site.
- The second instruction is `-e .[dev]`, which installs this project. The dot means "the project in the current folder". `[dev]` adds the extra tools the lectures need: Jupyter, the test runner and Numba (the compiler used in lecture 00c).
- `-e` makes it an **editable install**. A normal install copies the project's code into the environment. An editable install records where the project folder is, so a change to a file in `systematic/` takes effect the next time Python starts, with no reinstall.

**Nearest related concept:** a plain `pip install pandas`, with no version given. The similarity is that both download the package from the same place and install it into the active environment. The difference is which version arrives. A plain install takes the newest version published that day, so two people who install a month apart can end up with different versions and different results. An install through the constraints file takes the same version on every machine and on every day.

The install downloads about 300 MB and takes a few minutes. It ends with a line that begins `Successfully installed`.

**What to look for.** `(.venv)` must be at the start of the prompt before you run `pip install`. Without it, `pip` tries to install into the shared system Python and stops with a permission error or an `externally-managed-environment` error. That error is a protection built into the system Python, so the fix is to activate the environment, never to add `sudo`.

Route A is done. Go to section 6.

## 5. Route B: an environment with Miniconda

**The problem.** The machine's Python is too old, or `venv` does not work on it, so you need a Python of your own, installed without administrator rights.

**Miniconda** is a small installer for conda. It goes into your home folder and needs no administrator rights, and conda then creates an environment that contains Python 3.11 itself.

!!! warning "Check the licence before installing on a work machine"
    Miniconda is published by Anaconda under terms of service. It is free for individuals and for organisations with fewer than 200 employees, while a larger organisation needs a paid licence. On a work machine, ask the person who runs it whether Miniconda is allowed before you install it.

    **Miniforge** is a community-run installer that gives you the same `conda` command and takes its packages from the community channel conda-forge only. If Miniconda is not allowed, use Miniforge. Section 5.1 gives both sets of commands, and everything from section 5.2 on is identical.

### 5.1 Install conda

Run one of the two blocks.

Miniconda, for an `x86_64` machine:

```bash
cd ~
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p ~/miniconda3
~/miniconda3/bin/conda init bash
```

Miniforge, for any processor type:

```bash
cd ~
wget -O Miniforge3.sh "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3.sh -b -p ~/miniforge3
~/miniforge3/bin/conda init bash
```

**The commands, line by line.**

- `wget` downloads a file from an address. The file is an installer script of roughly 100 to 150 MB. If `uname -m` in section 2 printed `aarch64`, replace `x86_64` in the Miniconda address with `aarch64`.
- `bash` followed by the file name runs the installer. `-b` runs it without questions, which also means you accept its licence. `-p` gives the place to install, which is a new folder in your home folder.
- `conda init bash` adds a few lines to the file `~/.bashrc`, which the shell reads at every login. Those lines make the `conda` command available.

Now log out and log in again, or run `source ~/.bashrc`, so that the shell reads those lines. The prompt then starts with `(base)`, and this command works:

```bash
conda --version
```

`(base)` is conda's own environment. **Never install project packages into `base`.** It holds conda itself, and a broken `base` means reinstalling conda.

You can delete the installer file now: `rm ~/Miniconda3-latest-Linux-x86_64.sh` or `rm ~/Miniforge3.sh`.

### 5.2 Create the environment

```bash
conda create --name systematic --channel conda-forge --override-channels python=3.11
```

- `--name systematic` names the environment. conda keeps it inside its own folder, not in the project folder.
- `python=3.11` is the one package to put in it: Python, version 3.11.
- `--channel conda-forge --override-channels` says to download from the community channel conda-forge and from nowhere else. A **channel** is a server that holds conda packages. With Miniforge this is already the setting and the two options change nothing. With Miniconda they keep the environment off Anaconda's own channels, which are the ones the licence terms apply to.

conda lists what it will install and asks `Proceed ([y]/n)?`. Press Enter.

If conda instead asks you to accept terms of service, it means you left out the two channel options, so run the command again with them.

### 5.3 Activate it and install the library

```bash
conda activate systematic
```

The prompt now starts with `(systematic)` in place of `(base)`. Confirm that `python` is the new one:

```bash
python --version
```

It prints `Python 3.11` followed by a patch number. Then install the library with `pip`, from the project folder:

```bash
cd ~/systematic
python -m pip install -r requirements.txt
```

**Why `pip` inside a conda environment.** The packages this library needs, and the exact version of each, are listed in the project's `requirements.txt` and `constraints.txt`, in the form `pip` reads. conda supplies Python, and `pip` installs the rest into the active conda environment. Section 4.3 explains what the two files hold.

**What to look for.** Install with conda first and with `pip` after, as above. Do not go back and `conda install` more packages into this environment later, because conda does not know what `pip` put there and can overwrite it. If you need another package, `pip install` it.

## 6. Check that it works

**The problem.** "It installed" and "it works" are different claims, and the two commands below test the second one.

With the environment active and the project folder as the current folder:

```bash
python -c "import systematic, pandas; print(pandas.__version__)"
```

```bash
pytest -q tests/test_phase0.py
```

**How to read the output.**

- The first prints a pandas version number. An error that says `No module named 'systematic'` means the environment is not active, or the `pip install` of section 4.3 or 5.3 did not finish.
- The second runs a small set of the library's own tests. It ends with a line such as `9 passed`. Any line with `failed` or `error` means the install is incomplete, so run the `pip install` line again and read its last lines.

Lecture 00 repeats this check from inside a notebook: its first code cell prints the Python version and the version of every library, so you can see that Jupyter is using the same environment.

## 7. Open the lectures

**The problem.** The lectures are Jupyter notebooks. A **Jupyter notebook** is a file that holds text, code and the results of the code, and **JupyterLab** is the program that opens one in a web browser and runs its code. JupyterLab was installed into your environment by section 4.3 or 5.3, so there is nothing more to install. This section only gets it onto your screen. Lecture 00 then opens with a section on how a notebook works: cells, the kernel that runs them, and the keys you need.

JupyterLab is used through a web browser, and the remote machine has no screen. The browser has to run on your computer while the code runs on the remote machine.

The link between the two is an **SSH tunnel**: SSH carries one network port of the remote machine to the same port number on your computer. A **port** is a numbered channel on a machine, and Jupyter serves its pages on one.

**Step 1, on the remote machine.** With the environment active and the project folder as the current folder:

```bash
jupyter lab --no-browser --port 8888
```

Jupyter prints several lines and then keeps running. Among them is an address that begins `http://localhost:8888/lab?token=` followed by a long string. Copy the whole address, and leave this terminal open, because closing it stops Jupyter.

**Step 2, on your own computer.** Open a second terminal and run:

```bash
ssh -N -L 8888:localhost:8888 username@machine-address
```

- `-L 8888:localhost:8888` carries port 8888 of the remote machine to port 8888 of your computer.
- `-N` means "open the tunnel and run no command", so the terminal shows nothing and stays busy. That is correct, so leave it open.

**Step 3.** Paste the address from step 1 into the browser on your own computer. JupyterLab opens. In the file list on the left, open `notebooks` and then `00_python_crash_course.ipynb`.

**When it fails.**

- `Address already in use` in step 1 means someone else on the shared machine is using port 8888. Pick another number, such as 8901, and use it in all three places.
- If the browser says it cannot connect, the tunnel of step 2 is not running, or it uses a different number from step 1.
- If the first code cell fails with `No module named 'systematic'`, Jupyter was started with no environment active. Stop it with Ctrl+C, activate the environment and start it again.

**If the environment is on your own computer.** No tunnel is needed. Activate the environment, run `jupyter lab` with no options from the project folder, and the browser opens by itself.

**Another way.** The editor VS Code has an extension called Remote - SSH that connects to the remote machine, opens the project folder and runs notebooks there with no tunnel. After connecting, choose the interpreter inside `.venv`, or the conda environment `systematic`, when it asks which Python to use.

## 8. Every later login

!!! danger "Run git pull at every login"
    The lectures and the library are still being changed. `git pull` downloads the latest version of the project from GitHub into your project folder. Run it first at every login, before you open a lecture. Without it you are working on an old copy, and a lecture on the site can use a function that your copy does not have yet.

**The problem.** Two things do not carry over from one login to the next: the active environment, and a copy of the project that matches the latest version, so each new session needs both again.

Route A:

```bash
cd ~/systematic
git pull
source .venv/bin/activate
```

Route B:

```bash
cd ~/systematic
git pull
conda activate systematic
```

Then check that the prompt starts with `(.venv)` or `(systematic)`.

**How to read the output of `git pull`.**

- `Already up to date.` means nothing has changed since your last pull.
- A list of file names with plus and minus signs means those files changed and your copy now has the new versions. Because the install is editable, new library code is in use the next time Python starts. In a notebook that is already open, restart the kernel. If `pyproject.toml`, `requirements.txt` or `constraints.txt` is in the list, run `pip install -r requirements.txt` again to pick up any new package or version.
- `Your local changes to the following files would be overwritten by merge` means the pull did not happen. The next paragraph explains why and gives the fix.

**When `git pull` stops.** Running a lecture in Jupyter saves the new outputs into the notebook file, so the file on your machine is no longer the one you downloaded. If the same lecture has also changed on GitHub, git does not overwrite your version but lists the files and stops. Put the project's files back to the version of your last pull, then pull again:

```bash
git checkout -- .
git pull
```

`git checkout -- .` discards every edit you made to a file that belongs to the project. It does not touch a file you created yourself.

**What to look for.** Keep your own work in your own files. In JupyterLab, right-click a lecture in the file list, choose Duplicate, rename the copy and do your work in it. A file you created is not part of the project, so `git pull` never changes it and `git checkout -- .` never discards it.

**To leave an environment** without logging out, run `deactivate` for route A or `conda deactivate` for route B.

## 9. Start again from nothing

**The problem.** An environment can end up broken, for example by a half-finished install or a package upgraded by accident, and repairing it takes longer than replacing it.

An environment holds nothing of yours, because your notebooks and code are in the project folder outside it, so deleting the environment and building it again is safe.

Route A:

```bash
deactivate
rm -rf .venv
```

Then repeat section 4.

Route B:

```bash
conda deactivate
conda env remove --name systematic
```

Then repeat sections 5.2 and 5.3.

`rm -rf` deletes a folder and everything in it with no confirmation and no way back. Read the folder name twice before pressing Enter.

## Common mistakes

| What you see | The cause | What to do |
|---|---|---|
| `No module named 'systematic'` or `No module named 'pandas'` | No environment is active in this shell | Activate it (section 8) and check the prompt |
| `externally-managed-environment` or `Permission denied` from `pip install` | `pip` is trying to install into the system Python | Activate the environment first. Do not use `sudo` |
| `python: command not found` | No environment is active, and the system only has `python3` | Activate the environment. Inside it, `python` exists |
| `ensurepip is not available` when creating a `venv` | The system package `python3-venv` is missing | Ask for it to be installed, or take route B |
| `conda: command not found` after installing | The shell has not read `~/.bashrc` since `conda init` | Log out and in again, or run `source ~/.bashrc` |
| The prompt shows two prefixes, such as `(.venv) (base)` | A `venv` and a conda environment are active at once | Pick one route. Run `conda deactivate` until `(base)` is gone, or remove the `.venv` folder |
| Packages installed, but into `(base)` | `pip install` was run before `conda activate systematic` | Activate `systematic` and install again. Leave `base` alone |
| `Could not resolve host`, or a download that hangs | No internet access from the machine (see below) | Ask for the internal package index |
| `No space left on device` | Your home folder is full | Check with `df -h ~`. Delete old environments and the installer file |
| Jupyter opens but the notebook cannot import the library | Jupyter was started outside the environment | Stop it, activate, start it again |
| A lecture on the site uses a function that your copy does not have | Your copy of the project is old | Run `git pull` at every login (section 8) |
| `Your local changes to the following files would be overwritten by merge` from `git pull` | You ran or edited a lecture that has also changed on GitHub | `git checkout -- .`, then `git pull` (section 8). Work in copies of the lectures |

**No internet access.** Many work machines cannot reach the public internet, and are given an internal server that holds copies of the packages, called a **package index** or a **mirror**. If `pip install` cannot download, ask the person who runs the machine for the address of the internal index, then tell `pip` to use it once:

```bash
pip config set global.index-url ADDRESS-YOU-WERE-GIVEN
```

For conda the matching setting is a channel address, given the same way:

```bash
conda config --add channels ADDRESS-YOU-WERE-GIVEN
```

**Two more habits.**

- Never commit an environment folder to git. `.venv` is already listed in this project's `.gitignore`.
- Do not copy an environment from one machine or one folder to another, because it records the full path it was created at and stops working when moved. Create a new one instead, which takes a few minutes.

## Summary

- A virtual environment is a folder with its own Python and its own packages. Each project gets one, and nothing installed into it touches the rest of the machine.
- Route A uses the machine's Python: `python3 -m venv .venv`, then `source .venv/bin/activate`. It needs Python 3.11 or newer to be there already.
- Route B installs conda into your home folder and creates an environment with its own Python 3.11: `conda create --name systematic --channel conda-forge --override-channels python=3.11`, then `conda activate systematic`. Check the Miniconda licence on a work machine, or use Miniforge.
- On both routes the library is installed with `pip install -r requirements.txt` from the project folder, with the environment active. The file pins every package to the version the lectures were tested with.
- The prefix at the start of the prompt shows which environment is active. At every login, run `git pull` and then activate.
- Jupyter runs on the remote machine and is viewed on your computer through an SSH tunnel: `ssh -N -L 8888:localhost:8888 username@machine-address`.
- A broken environment is deleted and rebuilt, not repaired.

## Check your understanding

1. You log in and run `python -c "import systematic"`. It fails with `No module named 'systematic'`, although it worked yesterday. What is the most likely cause, and what do you type?
2. `python3 --version` prints `Python 3.9.18`. Which route do you take, and why can route A not work?
3. `requirements.txt` holds the line `-e .[dev]`. What does the `-e` change, and when do you have to run `pip install -r requirements.txt` again?
4. Your prompt starts with `(base)`. You run `pip install -r requirements.txt`. Where did the packages go, and what should you have done first?
5. Jupyter is running on the remote machine and prints an address that starts `http://localhost:8888`. You paste it into the browser on your laptop and it cannot connect. What is missing?
6. `pip install pandas` stops with `externally-managed-environment`. A colleague suggests `sudo pip install pandas`. Why is that the wrong fix?
7. An upgrade has broken your environment. What do you lose by deleting it, and how long does replacing it take?

## Answers

**Q1.** No environment is active, because activation ended when you logged out. Run `cd ~/systematic`, then `source .venv/bin/activate` (route A) or `conda activate systematic` (route B), and check the prefix on the prompt.

**Q2.** Route B. The library needs Python 3.11 or newer. `venv` builds an environment from a Python that is already on the machine, so on this machine it can only produce a Python 3.9 environment. conda downloads Python 3.11 itself.

**Q3.** It makes the install editable, which means the environment records where the project folder is and does not copy the code. A change to a file in `systematic/`, including one that arrives with `git pull`, is in use the next time Python starts. Run the line again only when `pyproject.toml`, `requirements.txt` or `constraints.txt` changes, because those files list the packages to install and their versions.

**Q4.** Into conda's `base` environment, which holds conda itself. Run `conda activate systematic` first, so the prompt starts with `(systematic)`, and then install.

**Q5.** The SSH tunnel. `localhost` in the browser means your laptop, and Jupyter is on the remote machine. Run `ssh -N -L 8888:localhost:8888 username@machine-address` in a second terminal on the laptop, leave it open, and load the address again.

**Q6.** The error says `pip` is about to change the Python that the operating system and every other user share. `sudo` would force that change through, on a machine where you probably do not have the right anyway. The fix is to activate a virtual environment, where `pip install` needs no special rights.

**Q7.** Nothing of yours, because the environment holds only installed packages, and your notebooks and code are in the project folder. Rebuilding takes the few minutes of the `pip install` line.

Next: lecture 00, the Python crash course.
