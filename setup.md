# Setup: VS Code or Cursor on Windows, Python on a Linux machine

Do this page before lecture 00. It gets the library and the lectures running on a Linux machine that you reach over SSH, for example a shared research machine at work, while you work in one program on your Windows computer: the editor **VS Code** or the editor **Cursor**. It assumes you have never set up Python and have never used either editor.

Everything on this page is done inside the editor window. You connect the editor to the Linux machine once, and after that its file list, its terminal and its notebooks all work on the Linux machine.

There are two routes for the Python environment, and you need only one:

- **Route A, `venv`.** It uses the Python that is already on the machine and has the fewest steps, so try it first.
- **Route B, Miniconda.** It installs its own Python into your home folder. Use it when the machine's Python is older than 3.11, or when route A fails.

## What you'll be able to do after this page

- Connect VS Code or Cursor on Windows to a Linux machine, and tell from the window whether you are connected.
- Open a terminal inside the editor and run commands on the Linux machine.
- Say what a virtual environment is and why every project gets its own.
- Create one with `venv`, or with Miniconda, and install this library into it.
- Install the two extensions that open notebooks, open a lecture, and choose the Python that runs it.
- Create a folder, a notebook and a Python file of your own, and install one more package when you need it.
- Update your copy of the project in every session with `git pull`.
- Delete a broken environment and build it again in a few minutes.

## What you need first

- A Windows computer with VS Code or Cursor installed. Both are installed like any other Windows program, from the installer on the maker's website.
- The address of the Linux machine and your username and password on it. The person who runs the machine gives you these.
- Nothing else is needed, and no Python knowledge is assumed.

The steps are the same on a Mac. Where this page says `Ctrl`, press `Cmd`.

## Start here: the shortest path

If the machine has Python 3.11 or newer, these twelve steps are the whole setup. Do them in order and wait for each one to finish.

| Step | Where | What to do |
|---|---|---|
| 1 | Editor | Open the Extensions view (`Ctrl+Shift+X`), search for `Remote - SSH` and click **Install** |
| 2 | Editor | Click the button in the bottom-left corner of the window and choose **Connect to Host...** |
| 3 | Editor | Type `username@machine-address` with your own values, press Enter, and type your password when a box at the top asks for it. A new window opens, connected to the Linux machine |
| 4 | Editor | In the new window, open a terminal with the menu **Terminal**, **New Terminal** |
| 5 | Terminal | `git clone https://github.com/ZainAlSaffi-Dev/systematic.git` |
| 6 | Editor | Menu **File**, **Open Folder...**, choose the folder `systematic`, click **OK**, and answer **Yes, I trust the authors** |
| 7 | Terminal | Open a new terminal and run the five commands in the block below, one at a time |
| 8 | Editor | In the Extensions view, search for `Python` and click **Install in SSH**. Do the same for `Jupyter` |
| 9 | Editor | In the file list on the left, open `notebooks` and click `00_python_crash_course.ipynb` |
| 10 | Editor | Click **Select Kernel** at the top right of the notebook, then **Python Environments...**, then the line that starts with `.venv` |
| 11 | Editor | Click the first code cell and press `Shift+Enter` |
| 12 | Editor | Read the output under the cell: it lists the Python version and every library |

The five commands of step 7:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import systematic; print('it works')"
```

| Line | What it does |
|---|---|
| 1 | Creates a virtual environment in a folder called `.venv` |
| 2 | Switches the environment on for this terminal |
| 3 | Updates `pip`, the program that installs packages |
| 4 | Installs this library and everything it needs into the environment, at the versions the lectures were tested with |
| 5 | Checks the install by loading the library |

If the last command prints `it works` and step 12 shows a list of versions, the setup is done. Read section 10 for where to keep your own work and section 11 for what to do in every later session.

If any step fails, do not carry on to the next one. Sections 1 to 9 explain each step, show what it should look like, and say what to do when it does not.

## 1. The terms

**The problem.** The steps above use about twenty words that a first-time user has not met, so each one is defined here once.

| Term | What it is |
|---|---|
| **Editor** | The program you write code in. On this page it is VS Code or Cursor. Cursor is built from VS Code, so the menus, the buttons and the steps are the same in both |
| **Extension** | An add-on that you install into the editor to give it one more ability, such as connecting to another machine or opening notebooks |
| **SSH** | A program that opens a connection to another computer over the network and runs commands there. It is already part of Windows |
| **Remote - SSH** | The extension that connects the editor to another machine over SSH. After connecting, the editor shows and edits the files of that machine |
| **Remote machine** | The Linux computer you connected to. Your files, your Python and your environments are stored there, not on your Windows computer |
| **Status bar** | The coloured strip along the bottom edge of the editor window |
| **Remote indicator** | The button at the left end of the status bar. It shows whether this window is connected to a remote machine, and clicking it lists the connection commands |
| **Command Palette** | A search box for every command the editor has. Open it with `Ctrl+Shift+P`, type part of a command's name and press Enter |
| **Explorer** | The file list on the left side of the window. It shows the folder that is open |
| **Terminal** | A panel where you type commands as text and read the replies as text. The editor has one built in, at the bottom of the window |
| **Shell** | The program inside the terminal that reads each line you type and runs it. On Linux it is usually `bash` |
| **Prompt** | The text the shell prints before the place where you type, for example `you@machine:~$`. It ends in a dollar sign. You do not type the prompt |
| **Home folder** | Your own folder on the remote machine, written `~`. You are allowed to create and delete files in it |
| **Python interpreter** | The program called `python` that reads Python code and runs it. A machine can hold several, of different versions |
| **Package** | Python code written by someone else that you install and then `import`, such as pandas |
| **pip** | The program that downloads packages and installs them |
| **Virtual environment** | A folder that holds one Python interpreter and its own set of installed packages, separate from every other environment on the machine |
| **Activate** | To switch an environment on in the current shell, so that `python` and `pip` mean the ones inside that environment |
| **conda** | A program that creates environments and can install Python itself, in any version |
| **Jupyter notebook** | A file ending in `.ipynb` that holds text, code and the results of the code. Every lecture is one |
| **Kernel** | The running Python that executes the code of one notebook. You choose which environment it comes from |

**What runs where.** After you connect, the editor is split across two computers, and knowing which part is on which explains most of what follows.

| Part | Where it runs |
|---|---|
| The window you look at, the keyboard and the mouse | Your Windows computer |
| The Remote - SSH extension | Your Windows computer |
| The project files and your own files | The Linux machine |
| The terminal's shell, and every command you type into it | The Linux machine |
| The virtual environment, Python and every package | The Linux machine |
| The Python and Jupyter extensions, and the kernel of each notebook | The Linux machine |

**Nearest related concept:** plain `ssh` typed into a terminal such as PowerShell. The similarity is that both open the same SSH connection with the same username and password, and both run your commands on the remote machine. The difference is how much of your work moves across. Plain `ssh` gives you a shell and nothing more, so the editor still sees only the files of your Windows computer. Remote - SSH also starts a small server program of the editor on the remote machine, and through it the Explorer, the editor tabs, the terminal and the notebooks all work on the remote machine's files.

**Why a virtual environment.** The Python that comes with a Linux machine is shared by every user and by the operating system. You are not allowed to install packages into it, and you should not want to, because two projects often need different versions of the same package and one shared set cannot hold both. A virtual environment gives one project its own set, so installing into it changes nothing outside its folder, and deleting the folder removes it completely.

**Nearest related concept:** `venv` and conda both create virtual environments. The similarity is that each produces a folder with its own `python`, its own packages and an activate command, and work inside it looks the same. The difference is that `venv` builds its environment on a Python that is already on the machine, so it cannot give you a newer Python than the machine has. conda downloads Python itself, so it can give you any version, and its install is larger.

## 2. Connect the editor to the Linux machine

**The problem.** The editor starts out seeing only your Windows computer, while the Python and the data are on the Linux machine. One extension and one command connect the two.

### 2.1 Install the Remote - SSH extension

1. Open the Extensions view. Use the menu **View**, **Extensions**, or press `Ctrl+Shift+X`.
2. Type `Remote - SSH` into the search box at the top.
3. Click **Install** on the extension with that name. In VS Code it is published by Microsoft, and in Cursor by Anysphere, the company that makes Cursor. If the entry shows no **Install** button, the extension is already installed and this step is done.

When the install finishes, the remote indicator appears at the left end of the status bar, in the bottom-left corner of the window. Before you connect it shows only a small symbol made of two angle brackets.

### 2.2 Connect

1. Click the remote indicator in the bottom-left corner. A list of commands opens at the top of the window.
2. Choose **Connect to Host...**.
3. Type `username@machine-address`, with your own username and the machine's address in place of those two words, and press Enter.
4. A new editor window opens. Everything from here on happens in the new window, and you can close the old one.
5. If a list asks for the platform of the remote host, choose **Linux**.
6. The first time, a message shows the machine's fingerprint and asks whether you want to continue. Choose **Continue**. The fingerprint identifies the machine, and the editor remembers it so that it can warn you if a different machine answers at that address later.
7. A box at the top asks for your password. Type it and press Enter. The characters are hidden while you type.

On the first connection the editor then installs its server program into your home folder on the remote machine, which takes about a minute, and a message in the bottom-right corner shows the progress.

**How to read the result.** The remote indicator now reads `SSH: machine-address`. That text is the proof that this window is connected. A window whose indicator shows only the two angle brackets is working on your Windows computer, and nothing you do in it reaches the Linux machine.

### 2.3 The window after connecting

This drawing shows the connected window as it looks at the end of this page, with a lecture open. The numbers are the six parts that the rest of the page uses.

![A drawing of the editor window, with six numbered parts](images/editor_window.svg)

| Number | Part | What you use it for |
|---|---|---|
| 1 | Remote indicator | Shows `SSH: machine-address` when connected. Click it to connect or to close the connection |
| 2 | Explorer | The files of the folder that is open on the remote machine. Click a file to open it |
| 3 | Extensions view | The icon that opens the list of extensions, where you search for and install them |
| 4 | Notebook toolbar | The buttons that add cells, run all cells and restart the kernel |
| 5 | Kernel picker | Shows which Python runs this notebook. It reads **Select Kernel** until you choose one |
| 6 | Terminal | A shell on the remote machine, where you type the commands on this page |

In VS Code the icons of parts 2 and 3 are in a column on the left edge of the window. In Cursor the same icons are in a row along the top of the file list. The menus **View**, **Explorer** and **View**, **Extensions** open them in both.

### 2.4 Save the host so that you do not retype it

1. Click the remote indicator and choose **Connect to Host...**, then **Add New SSH Host...**.
2. Type `ssh username@machine-address` and press Enter.
3. Choose the first file offered, which ends in `.ssh\config` inside your Windows user folder.

The machine is now in the list that **Connect to Host...** shows, so connecting next time is two clicks and the password.

??? note "Optional: stop typing the password, with an SSH key"
    With a password, the editor asks for it at every connection and again each time the window reloads. An **SSH key** is a pair of files that proves who you are in place of the password. One file stays on your Windows computer and the other is copied to the remote machine once.

    Some organisations do not allow SSH keys, so ask the person who runs the machine first.

    In a window that is **not** connected, open a terminal with **Terminal**, **New Terminal**. This terminal is PowerShell on your Windows computer. Create the key:

    ```powershell
    ssh-keygen -t ed25519
    ```

    Press Enter at each question to accept the default file name and an empty passphrase. Then copy the public half of the key to the remote machine, with your own values in the first line:

    ```powershell
    $USER_AT_HOST="username@machine-address"
    $PUBKEYPATH="$HOME\.ssh\id_ed25519.pub"
    $pubKey=(Get-Content "$PUBKEYPATH" | Out-String); ssh "$USER_AT_HOST" "mkdir -p ~/.ssh && chmod 700 ~/.ssh && echo '${pubKey}' >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
    ```

    It asks for the password one last time. From then on the editor connects without asking.

**When it fails.**

| What you see | The cause | What to do |
|---|---|---|
| A message that `ssh` cannot be found | The Windows SSH program is not installed | Open Windows Settings, search for **Optional features**, and add **OpenSSH Client**. Then restart the editor |
| `Connection timed out` | Your computer cannot reach the machine | Check the address. Many work machines can only be reached from the office network or through a VPN |
| `Permission denied` | The username or the password is wrong | Type them again. The username is the one on the Linux machine, which can differ from your Windows one |
| The progress message stays on downloading the server | The remote machine cannot reach the internet | Open the Command Palette (`Ctrl+Shift+P`), run **Preferences: Open Settings (UI)**, search for `localServerDownload`, and set it to `always`. The editor then downloads the server on your computer and copies it across |
| A message that the remote host does not meet the prerequisites | The Linux version on the machine is too old for the editor's server | Ask the person who runs the machine. You cannot fix this yourself |

To find out whether a failure comes from the editor or from the connection, open a terminal in a window that is not connected and type `ssh username@machine-address`. If that also fails, the network, the address or the password is the cause, and the editor is not.

## 3. Open a terminal and look at what the machine has

**The problem.** Which route to take depends on the Python the machine already has, and four commands show you what that is.

In the connected window, open a terminal with the menu **Terminal**, **New Terminal**, or with ``Ctrl+` `` (the key above Tab). A panel opens at the bottom of the window and shows a prompt such as `you@machine:~$`. This is a `bash` shell on the Linux machine, although the window is on Windows, so every command on this page is a Linux command.

Click inside the terminal, type a command, and press Enter to run it. To paste a command you copied from this page, press `Ctrl+V` or right-click inside the terminal.

Run these four checks.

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
| Python 3.11 or newer | Route A (section 5) |
| A newer Python under a longer name, such as `python3.12` | Route A, typing that name where the guide says `python3` |
| Python 3.10 or older, or no Python | Route B (section 6) |
| Route A fails at the `venv` step and you cannot get it fixed | Route B (section 6) |
| A Python newer than 3.14, and the install of section 5.3 fails | Route B (section 6), which gives you Python 3.11 |

## 4. Get the code and open the project folder

**The problem.** The project is stored on GitHub. You need a copy of it on the remote machine, and the editor has to be told that this copy is the folder you are working in.

### 4.1 Download the project

In the terminal:

```bash
cd ~
git clone https://github.com/ZainAlSaffi-Dev/systematic.git
```

- `cd ~` moves to your home folder. `cd` means change directory.
- `git clone` followed by an address downloads the whole project into a new folder named after it, here `systematic`.

**When it fails.** A message such as `Could not resolve host` or a clone that hangs means the machine cannot reach GitHub, which is common because many work machines are cut off from the internet on purpose. Ask the person who runs the machine how code is brought onto it. The same question covers the package downloads in sections 5 and 6, so ask both at once (see "No internet access" under Common mistakes).

### 4.2 Open the folder in the editor

1. Use the menu **File**, **Open Folder...**.
2. A box at the top shows the folders of your home folder on the remote machine. Click `systematic`, then click **OK**.
3. The window reloads, and it can ask for your password again.
4. A message asks whether you trust the authors of the files in this folder. Choose **Yes, I trust the authors**. Without it the editor opens the folder in a restricted mode in which notebooks cannot run.

**How to read the result.** The Explorer on the left now lists `notebooks`, `systematic`, `data`, `docs`, `tests` and `pyproject.toml`. The title of the window and the top of the Explorer both show `systematic`. This folder is called the **project folder** on the rest of this page.

**What to look for.** Reloading the window closed the terminal of section 3. Open a new one with **Terminal**, **New Terminal**. A terminal that is opened while a folder is open starts inside that folder, so its prompt ends in `~/systematic$` and you do not need `cd`. Every later command on this page is run from there.

## 5. Route A: an environment with `venv`

**The problem.** Create an environment for this project from the machine's own Python, and install the library into it.

`venv` is a **module**, a file of Python code that can be run or imported, and it ships with Python, so it needs no download.

### 5.1 Create the environment

```bash
python3 -m venv .venv
```

- `python3 -m venv` runs the `venv` module.
- `.venv` is the name of the folder to create. The leading dot hides it from a plain `ls`, and the name is the one the editor looks for.

The command prints nothing when it works and takes a few seconds. A folder called `.venv` then appears in the Explorer.

**When it fails.** On Debian and Ubuntu machines the message `ensurepip is not available` means a system package called `python3-venv` is missing. You cannot install it yourself, so ask the person who runs the machine to install it, or take route B.

### 5.2 Activate it

```bash
source .venv/bin/activate
```

The prompt now starts with `(.venv)`, and that prefix is how you know the environment is active. Confirm it:

```bash
which python
```

The reply ends in `systematic/.venv/bin/python`. Before activation the same command replies with a system path such as `/usr/bin/python`, or with nothing.

Activation lasts for the current terminal only, so a new terminal can start with no environment active, and then you run the `source` line again (section 11).

### 5.3 Install the library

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
- The second instruction is `-e .[dev]`, which installs this project. The dot means "the project in the current folder". `[dev]` adds the extra tools the lectures need: Jupyter (which includes the kernel that runs notebooks), the test runner and Numba (the compiler used in lecture 00c).
- `-e` makes it an **editable install**. A normal install copies the project's code into the environment. An editable install records where the project folder is, so a change to a file in `systematic/` takes effect the next time Python starts, with no reinstall.

**Nearest related concept:** a plain `pip install pandas`, with no version given. The similarity is that both download the package from the same place and install it into the active environment. The difference is which version arrives. A plain install takes the newest version published that day, so two people who install a month apart can end up with different versions and different results. An install through the constraints file takes the same version on every machine and on every day.

The install downloads about 300 MB and takes a few minutes. It ends with a line that begins `Successfully installed`.

**What to look for.** `(.venv)` must be at the start of the prompt before you run `pip install`. Without it, `pip` tries to install into the shared system Python and stops with a permission error or an `externally-managed-environment` error. That error is a protection built into the system Python, so the fix is to activate the environment, never to add `sudo`.

Route A is done. Go to section 7.

## 6. Route B: an environment with Miniconda

**The problem.** The machine's Python is too old, or `venv` does not work on it, so you need a Python of your own, installed without administrator rights.

**Miniconda** is a small installer for conda. It goes into your home folder and needs no administrator rights, and conda then creates an environment that contains Python 3.11 itself.

!!! warning "Check the licence before installing on a work machine"
    Miniconda is published by Anaconda under terms of service. It is free for individuals and for organisations with fewer than 200 employees, while a larger organisation needs a paid licence. On a work machine, ask the person who runs it whether Miniconda is allowed before you install it.

    **Miniforge** is a community-run installer that gives you the same `conda` command and takes its packages from the community channel conda-forge only. If Miniconda is not allowed, use Miniforge. Section 6.1 gives both sets of commands, and everything from section 6.2 on is identical.

### 6.1 Install conda

Run one of the two blocks in the terminal.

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

- `wget` downloads a file from an address. The file is an installer script of roughly 100 to 150 MB. If `uname -m` in section 3 printed `aarch64`, replace `x86_64` in the Miniconda address with `aarch64`.
- `bash` followed by the file name runs the installer. `-b` runs it without questions, which also means you accept its licence. `-p` gives the place to install, which is a new folder in your home folder.
- `conda init bash` adds a few lines to the file `~/.bashrc`, which the shell reads each time a terminal starts. Those lines make the `conda` command available.

Now close the terminal with the bin icon at its top right and open a new one, so that the shell reads those lines. The prompt then starts with `(base)`, and this command works:

```bash
conda --version
```

`(base)` is conda's own environment. **Never install project packages into `base`.** It holds conda itself, and a broken `base` means reinstalling conda.

You can delete the installer file now: `rm ~/Miniconda3-latest-Linux-x86_64.sh` or `rm ~/Miniforge3.sh`.

### 6.2 Create the environment

```bash
conda create --name systematic --channel conda-forge --override-channels python=3.11
```

- `--name systematic` names the environment. conda keeps it inside its own folder, not in the project folder.
- `python=3.11` is the one package to put in it: Python, version 3.11.
- `--channel conda-forge --override-channels` says to download from the community channel conda-forge and from nowhere else. A **channel** is a server that holds conda packages. With Miniforge this is already the setting and the two options change nothing. With Miniconda they keep the environment off Anaconda's own channels, which are the ones the licence terms apply to.

conda lists what it will install and asks `Proceed ([y]/n)?`. Press Enter.

If conda instead asks you to accept terms of service, it means you left out the two channel options, so run the command again with them.

### 6.3 Activate it and install the library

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

**Why `pip` inside a conda environment.** The packages this library needs, and the exact version of each, are listed in the project's `requirements.txt` and `constraints.txt`, in the form `pip` reads. conda supplies Python, and `pip` installs the rest into the active conda environment. Section 5.3 explains what the two files hold.

**What to look for.** Install with conda first and with `pip` after, as above. Do not go back and `conda install` more packages into this environment later, because conda does not know what `pip` put there and can overwrite it. If you need another package, `pip install` it (section 10.4).

## 7. Check that it works

**The problem.** "It installed" and "it works" are different claims, and the two commands below test the second one.

With the environment active and the terminal in the project folder:

```bash
python -c "import systematic, pandas; print(pandas.__version__)"
```

```bash
pytest -q tests/test_phase0.py
```

**How to read the output.**

- The first prints a pandas version number. An error that says `No module named 'systematic'` means the environment is not active, or the `pip install` of section 5.3 or 6.3 did not finish.
- The second runs a small set of the library's own tests. It ends with a line such as `9 passed`. Any line with `failed` or `error` means the install is incomplete, so run the `pip install` line again and read its last lines.

Lecture 00 repeats this check from inside a notebook: its first code cell prints the Python version and the version of every library, so you can see that the notebook is using the same environment.

## 8. Install the Python and Jupyter extensions

**The problem.** The environment can now run Python, but the editor cannot yet open a notebook or find the environment. Two more extensions give it both abilities.

An extension is installed in one of two places. Remote - SSH was installed on your Windows computer, because it is the part that makes the connection. The two extensions below have to be installed **on the Linux machine**, because they work with the files and the Python that are there. The editor handles this: in a connected window, the install button of such an extension reads **Install in SSH: machine-address**.

1. Open the Extensions view (`Ctrl+Shift+X`).
2. Search for `Python` and click **Install in SSH: machine-address** on the extension with exactly that name, published by Microsoft.
3. Search for `Jupyter` and do the same.

| Extension | Installed on | What it does | Needed |
|---|---|---|---|
| **Remote - SSH** | Your Windows computer | Connects the editor to the Linux machine | Yes, section 2 |
| **Python** | The Linux machine | Finds the environments on the machine, and adds Python support for `.py` files: colouring, name completion and error marks | Yes |
| **Jupyter** | The Linux machine | Opens `.ipynb` files as notebooks and runs their cells through a kernel | Yes |

Both extensions bring a few helper extensions with them. VS Code adds a language helper called Pylance and Cursor adds its own, and Jupyter adds small ones such as the notebook renderers that draw charts. Leave all of them installed. Nothing else is needed for the lectures.

**How to read the result.** The Extensions view of a connected window has two lists: one headed **Local** for your Windows computer and one headed **SSH: machine-address** for the Linux machine. Python and Jupyter must be in the second list.

**Nearest related concept:** a Python package, such as pandas. The similarity is that an extension and a package are both code written by someone else that you download and install by name. The difference is what they extend. An extension adds an ability to the editor and is installed from the Extensions view, while a package adds functions to Python and is installed into an environment with `pip`. Installing the Jupyter extension does not install pandas, and `pip install` cannot install an extension.

**Cursor.** Cursor takes its extensions from a different catalogue than VS Code, called Open VSX. Python and Jupyter are both in it under the same names, and the steps are the same.

**When it fails.** An install that stays on "Installing" means the remote machine cannot reach the internet, because an extension for the remote machine is downloaded by the remote machine. Ask the person who runs it how extensions are brought onto it. The editor can also install an extension from a file that ends in `.vsix`, with the command **Extensions: Install from VSIX...** in the Command Palette.

## 9. Open a lecture and choose the kernel

**The problem.** A notebook does not run its own code. It passes each code cell to a kernel, and you have to tell the editor that the kernel is the Python of the environment you built.

### 9.1 Open the first lecture

In the Explorer, click `notebooks` to open the folder, then click `00_python_crash_course.ipynb`. It opens as a notebook: formatted text, with code in grey boxes and the saved results under them.

### 9.2 Choose the kernel

1. Click **Select Kernel** at the top right of the notebook.
2. Choose **Python Environments...**.
3. Choose the environment you built. On route A it is the line that starts with `.venv` and shows the path `.venv/bin/python`. On route B it is the line `systematic`, marked as a conda environment.

The button now shows the name of the environment in place of **Select Kernel**. The editor remembers the choice for this notebook, but every other notebook asks once when you first run it.

### 9.3 Run the first cell

Click the first code cell, the one that begins with `import sys`, and press `Shift+Enter`. After a few seconds a list appears under it: the Python version, one line for each library, and a last line saying that the library of this repo loaded. That list is the proof that the notebook, the kernel and the environment are connected.

Lecture 00 then opens with a section on how a notebook works: cells, the kernel, and why the order in which you run cells matters. These are the controls it uses, and where they are in the editor:

| What you want to do | Where |
|---|---|
| Run one cell | Click the cell and press `Shift+Enter`, or click the triangle to its left |
| Run every cell from the top | **Run All** in the notebook toolbar |
| Empty the kernel's memory | **Restart** in the notebook toolbar |
| Stop a cell that is taking too long | **Interrupt** in the notebook toolbar, or the square to the left of the running cell |
| Add a cell | **+ Code** or **+ Markdown** in the notebook toolbar |
| Remove every saved result | **Clear All Outputs** in the notebook toolbar |
| See the variables the kernel holds | **Variables** in the notebook toolbar |
| Save the notebook | `Ctrl+S` |

If the window is narrow, some of these buttons are behind the three dots at the right end of the toolbar.

**Nearest related concept:** JupyterLab, the program most notebook guides on the internet describe. The similarity is that it opens the same `.ipynb` files, runs them through the same kind of kernel and uses the same keys. The difference is where it runs and how it is reached. JupyterLab is started from a terminal with `jupyter lab` and used through a web browser, which on a remote machine needs an extra network connection. The notebook editor of VS Code and Cursor is part of the window you already have, so nothing more has to be started.

**When it fails.**

| What you see | The cause | What to do |
|---|---|---|
| The file opens as a long page of text in braces and quotation marks | The Jupyter extension is not installed on the Linux machine | Section 8. Then close the file and open it again |
| The environment is not in the list of **Python Environments...** | The Python extension is not installed on the Linux machine, or the folder that is open is not the project folder | Check section 8 and section 4.2. Then open the Command Palette (`Ctrl+Shift+P`) and run **Developer: Reload Window** |
| A message offers to install `ipykernel` | The kernel you chose is not the environment of this guide | Do not install. Click the kernel picker and choose `.venv` or `systematic` |
| `No module named 'systematic'` under the first cell | The kernel is another Python, such as the system one | Click the kernel picker and choose `.venv` or `systematic` |
| The cells cannot be run and a banner says Restricted Mode | The folder was not trusted | Click the banner, or run **Workspaces: Manage Workspace Trust** from the Command Palette, and trust the folder |

## 10. Your own folder, notebook and packages

**The problem.** The lectures belong to the project and are replaced by newer versions at every update, so your own work needs a place of its own that an update never touches.

### 10.1 Create a folder

1. Move the mouse over the Explorer. Four small icons appear at the top, next to the name `SYSTEMATIC`.
2. Click the second one, **New Folder...**. If a folder is selected in the Explorer, the new folder is created inside it, so first click an empty area below the file list to select nothing.
3. Type `my_work` and press Enter.

The folder is on the Linux machine, next to `notebooks`. Right-clicking in the Explorer gives the same commands in a menu: **New File...**, **New Folder...**, **Rename...** and **Delete**.

### 10.2 Create a notebook

1. Right-click the folder `my_work` and choose **New File...**.
2. Type `first_notebook.ipynb` and press Enter. The ending `.ipynb` is what makes the file a notebook, and it opens as an empty one with a single code cell.
3. Click **Select Kernel** and choose the environment, as in section 9.2.
4. Type this into the cell and press `Shift+Enter`:

```python
import pandas as pd
from systematic import data

print(pd.__version__)
```

**How to read the output.** The cell prints `3.1.2`, the pandas version that `constraints.txt` pins. The second line loaded without an error, which shows that a notebook in your own folder can use the library, because the editable install of section 5.3 made it available to every file that runs in the environment.

Add cells with **+ Code** and **+ Markdown**, and save with `Ctrl+S`. A dot on the tab of a file means it has changes that are not saved.

### 10.3 Create a Python file

A notebook is for exploring. A function that is finished goes into a **script**, which is a text file of Python ending in `.py`.

1. Right-click `my_work`, choose **New File...**, and type `first_script.py`.
2. Type `print("hello from a script")` into it and save with `Ctrl+S`.
3. Run it from the terminal, with the environment active:

```bash
python my_work/first_script.py
```

The terminal prints `hello from a script`. Lecture 00 explains how a script and a notebook differ.

### 10.4 The packages you have, and adding one more

`pip install -r requirements.txt` already installed everything the lectures use, so you do not install these again.

| Package | What it is for |
|---|---|
| numpy | Arrays of numbers and fast arithmetic on them |
| pandas | Tables with labelled rows and columns, and time series |
| scipy | Statistical distributions and optimisers |
| statsmodels | Statistical tests and time-series models |
| scikit-learn | Machine-learning models |
| matplotlib | Charts drawn as pictures |
| plotly | Interactive charts |
| numba | A compiler that makes loops fast (lecture 00c) |
| ipykernel, jupyterlab | The kernel that runs notebooks, and JupyterLab |
| pytest | The program that runs the library's tests |

When your own project needs a package that is not in the list, install it in the terminal with the environment active. `package-name` stands for the name of the package:

```bash
pip install -c constraints.txt package-name
```

`-c constraints.txt` keeps every package the lectures use at its tested version while the new one is added. Then click **Restart** in the toolbar of any open notebook, because a kernel finds a newly installed package only when it starts.

**What to look for.** Install from the terminal and check for the `(.venv)` or `(systematic)` prefix first. A package installed with no environment active goes to a different Python, and the notebook will not find it.

## 11. Every later session

!!! danger "Run git pull in every session"
    The lectures and the library are still being changed. `git pull` downloads the latest version of the project from GitHub into your project folder. Run it first in every session, before you open a lecture. Without it you are working on an old copy, and a lecture on the site can use a function that your copy does not have yet.

**The problem.** Three things do not carry over from one session to the next: the connection, the active environment of the terminal, and a copy of the project that matches the latest version.

1. Open the editor and use the menu **File**, **Open Recent**. Click the line that contains `systematic` and `[SSH: machine-address]`. The editor connects, asks for your password and opens the project folder in one step. If the line is not there, connect as in section 2.2 and open the folder as in section 4.2.
2. Check that the remote indicator in the bottom-left corner reads `SSH: machine-address`.
3. Open a terminal with **Terminal**, **New Terminal** and run the two lines for your route.

Route A:

```bash
git pull
source .venv/bin/activate
```

Route B:

```bash
git pull
conda activate systematic
```

Then check that the prompt starts with `(.venv)` or `(systematic)`. The Python extension often activates the environment in a new terminal by itself, and running the line again is safe.

A notebook does not depend on the terminal. Its kernel is the environment you chose with the kernel picker, and the editor remembers that choice, so a lecture runs whether or not a terminal is open.

**How to read the output of `git pull`.**

- `Already up to date.` means nothing has changed since your last pull.
- A list of file names with plus and minus signs means those files changed and your copy now has the new versions. Because the install is editable, new library code is in use the next time Python starts. In a notebook that is already open, click **Restart**. If `pyproject.toml`, `requirements.txt` or `constraints.txt` is in the list, run `pip install -r requirements.txt` again to pick up any new package or version.
- `Your local changes to the following files would be overwritten by merge` means the pull did not happen. The next paragraph explains why and gives the fix.

**When `git pull` stops.** Running a lecture and saving it stores the new outputs in the notebook file, so the file on the machine is no longer the one you downloaded. If the same lecture has also changed on GitHub, git does not overwrite your version but lists the files and stops. Put the project's files back to the version of your last pull, then pull again:

```bash
git checkout -- .
git pull
```

`git checkout -- .` discards every edit you made to a file that belongs to the project. It does not touch a file you created yourself, so the folder `my_work` is safe.

**What to look for.** Keep your own work in your own files. To experiment with a lecture, right-click it in the Explorer and choose **Copy**, then right-click `my_work` and choose **Paste**, and work in that copy. A file you created is not part of the project, so `git pull` never changes it and `git checkout -- .` never discards it.

**To end a session,** save your files and close the window, or click the remote indicator and choose **Close Remote Connection**. Closing the window stops the kernels, so the variables of an open notebook are lost, while everything saved in a file stays.

## 12. Start again from nothing

**The problem.** An environment can end up broken, for example by a half-finished install or a package upgraded by accident, and repairing it takes longer than replacing it.

An environment holds nothing of yours, because your notebooks and code are in the project folder outside it, so deleting the environment and building it again is safe.

Route A, in the terminal:

```bash
deactivate
rm -rf .venv
```

Then repeat section 5.

Route B:

```bash
conda deactivate
conda env remove --name systematic
```

Then repeat sections 6.2 and 6.3.

`rm -rf` deletes a folder and everything in it with no confirmation and no way back. Read the folder name twice before pressing Enter.

After rebuilding, run **Developer: Reload Window** from the Command Palette, and choose the kernel again in each notebook if it asks.

## Common mistakes

| What you see | The cause | What to do |
|---|---|---|
| The Explorer shows the folders of your Windows computer | The window is not connected | Look at the remote indicator. Connect (section 2.2) and open the project folder (section 4.2) |
| A command such as `ls` or `source` is not recognised | The terminal is PowerShell on Windows, because the window is not connected | Connect first, then open a new terminal |
| `No module named 'systematic'` or `No module named 'pandas'` in the terminal | No environment is active in this terminal | Activate it (section 11) and check the prompt |
| `No module named 'systematic'` in a notebook | The notebook's kernel is not the environment | Click the kernel picker and choose `.venv` or `systematic` (section 9.2) |
| `externally-managed-environment` or `Permission denied` from `pip install` | `pip` is trying to install into the system Python | Activate the environment first. Do not use `sudo` |
| `python: command not found` | No environment is active, and the system only has `python3` | Activate the environment. Inside it, `python` exists |
| `ensurepip is not available` when creating a `venv` | The system package `python3-venv` is missing | Ask for it to be installed, or take route B |
| `conda: command not found` after installing | The shell has not read `~/.bashrc` since `conda init` | Close the terminal and open a new one |
| The prompt shows two prefixes, such as `(.venv) (base)` | A `venv` and a conda environment are active at once | Pick one route. Run `conda deactivate` until `(base)` is gone, or remove the `.venv` folder |
| Packages installed, but into `(base)` | `pip install` was run before `conda activate systematic` | Activate `systematic` and install again. Leave `base` alone |
| `Could not resolve host`, or a download that hangs | No internet access from the machine (see below) | Ask for the internal package index |
| `No space left on device` | Your home folder is full | Check with `df -h ~`. Delete old environments and the installer file |
| A lecture on the site uses a function that your copy does not have | Your copy of the project is old | Run `git pull` in every session (section 11) |
| `Your local changes to the following files would be overwritten by merge` from `git pull` | You ran and saved a lecture that has also changed on GitHub | `git checkout -- .`, then `git pull` (section 11). Work in copies of the lectures |
| The editor asks for the password several times | Each reload of the window opens the connection again | This is normal with a password. An SSH key removes it (section 2.4) |

**No internet access.** Many work machines cannot reach the public internet, and are given an internal server that holds copies of the packages, called a **package index** or a **mirror**. If `pip install` cannot download, ask the person who runs the machine for the address of the internal index, then tell `pip` to use it once:

```bash
pip config set global.index-url ADDRESS-YOU-WERE-GIVEN
```

For conda the matching setting is a channel address, given the same way:

```bash
conda config --add channels ADDRESS-YOU-WERE-GIVEN
```

The editor's own downloads are covered in sections 2 and 8: the setting `localServerDownload` for the editor's server, and a `.vsix` file for an extension.

**Three more habits.**

- Never commit an environment folder to git. `.venv` is already listed in this project's `.gitignore`.
- Do not copy an environment from one machine or one folder to another, because it records the full path it was created at and stops working when moved. Create a new one instead, which takes a few minutes.
- Do not keep files you care about only on the remote machine without asking how it is backed up. A shared machine can be wiped or replaced.

## Summary

- The editor runs on your Windows computer and connects to the Linux machine with the Remote - SSH extension: click the remote indicator in the bottom-left corner, choose **Connect to Host...**, and type `username@machine-address`. The indicator reads `SSH: machine-address` when the window is connected.
- In a connected window the Explorer, the terminal and the notebooks all work on the Linux machine. **Terminal**, **New Terminal** opens a `bash` shell there, and **File**, **Open Folder...** chooses the folder to work in.
- A virtual environment is a folder with its own Python and its own packages. Each project gets one, and nothing installed into it touches the rest of the machine.
- Route A uses the machine's Python: `python3 -m venv .venv`, then `source .venv/bin/activate`. It needs Python 3.11 or newer to be there already.
- Route B installs conda into your home folder and creates an environment with its own Python 3.11: `conda create --name systematic --channel conda-forge --override-channels python=3.11`, then `conda activate systematic`. Check the Miniconda licence on a work machine, or use Miniforge.
- On both routes the library is installed with `pip install -r requirements.txt` from the project folder, with the environment active. The file pins every package to the version the lectures were tested with.
- The Python and Jupyter extensions are installed on the Linux machine, from the Extensions view of a connected window. A notebook runs on the kernel you choose with **Select Kernel**, and the choice has to be the environment you built.
- Your own folders, notebooks and scripts are created from the Explorer and kept apart from the lectures. In every session, run `git pull` first.
- A broken environment is deleted and rebuilt, not repaired.

## Check your understanding

1. You open the editor and type `source .venv/bin/activate` into a terminal. The reply says that `source` is not recognised. What does the remote indicator show, and what do you do?
2. `python3 --version` prints `Python 3.9.18`. Which route do you take, and why can route A not work?
3. `requirements.txt` holds the line `-e .[dev]`. What does the `-e` change, and when do you have to run `pip install -r requirements.txt` again?
4. Your prompt starts with `(base)`. You run `pip install -r requirements.txt`. Where did the packages go, and what should you have done first?
5. The terminal prompt starts with `(.venv)` and `python -c "import systematic"` works there. The first cell of lecture 00 still fails with `No module named 'systematic'`. What is wrong, and where do you fix it?
6. `pip install pandas` stops with `externally-managed-environment`. A colleague suggests `sudo pip install pandas`. Why is that the wrong fix?
7. You installed the Jupyter extension, and a notebook still opens as a page of text in braces. The Extensions view lists Jupyter under **Local**. What happened, and what do you click?
8. An upgrade has broken your environment. What do you lose by deleting it, and how long does replacing it take?

## Answers

**Q1.** It shows only the two angle brackets, with no `SSH: machine-address`, so the window is not connected and the terminal is PowerShell on your Windows computer. Click the remote indicator, choose **Connect to Host...**, open the project folder, and open a new terminal in the connected window.

**Q2.** Route B. The library needs Python 3.11 or newer. `venv` builds an environment from a Python that is already on the machine, so on this machine it can only produce a Python 3.9 environment. conda downloads Python 3.11 itself.

**Q3.** It makes the install editable, which means the environment records where the project folder is and does not copy the code. A change to a file in `systematic/`, including one that arrives with `git pull`, is in use the next time Python starts. Run the line again only when `pyproject.toml`, `requirements.txt` or `constraints.txt` changes, because those files list the packages to install and their versions.

**Q4.** Into conda's `base` environment, which holds conda itself. Run `conda activate systematic` first, so the prompt starts with `(systematic)`, and then install.

**Q5.** The terminal and the notebook choose their Python separately. The terminal uses the environment that is active in it, while the notebook uses the kernel named at its top right, and that kernel is some other Python. Click the kernel picker, choose **Python Environments...** and then `.venv`, and run the cell again.

**Q6.** The error says `pip` is about to change the Python that the operating system and every other user share. `sudo` would force that change through, on a machine where you probably do not have the right anyway. The fix is to activate a virtual environment, where `pip install` needs no special rights.

**Q7.** The extension was installed on your Windows computer, in a window that was not connected, and the notebook file is on the Linux machine. In the connected window, open the Extensions view, find Jupyter and click **Install in SSH: machine-address**, then close the file and open it again.

**Q8.** Nothing of yours, because the environment holds only installed packages, and your notebooks and code are in the project folder. Rebuilding takes the few minutes of the `pip install` line.

Next: lecture 00, the Python crash course.
