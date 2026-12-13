# 00 · Python crash course (just enough for stat arb)

You don't need to be good at Python to use this library. Every function body in `systematic/` is built from a small set of Python and numpy pieces: variables, lists, dicts, functions, numpy arrays, vectorised maths, the missing-value marker `np.nan`, and random numbers with a fixed seed. This lecture covers exactly those, each with a tiny example you can check on paper and the place the library uses it. pandas, the table library on top of numpy, gets its own lecture (00b); section 9 here is a short preview.

## What you'll be able to do after this lecture

- Say what a Jupyter notebook, a cell and a kernel are, run cells, and restart the kernel when the results no longer match the code.
- Import the libraries and read the type of any value (`int`, `float`, `str`, `bool`, `None`).
- Use lists and dicts, including the dict every statistical test in the library returns.
- Write a function with arguments, defaults and a docstring, the same shape as every function in the library.
- Build numpy arrays and do vectorised maths on them: returns, means, standard deviations, boolean masks, cumulative sums.
- Explain what `np.nan` does to arithmetic and how to detect it.
- Generate reproducible random numbers with a seed and build a random walk from them.

## What you need first

Nothing. No Python, no finance.

The setup guide comes before this lecture, so that the file is open in your editor (VS Code or Cursor) and you can run it. The lecture then opens with **Start here**, which is about the notebook itself: what the file is, which program runs its code, and how to run a cell. Sections 1 to 9 are the Python.

---
# Start here · How a Jupyter notebook works

**The problem.** Every lecture in this repo is a Jupyter notebook, and so is most of the research code you will write. Before any Python, you need to know what the file in front of you is, which program runs its code, and why running the same cells in a different order can give a different answer.

**Prerequisites:** the setup guide, so that this file is open in VS Code or Cursor with a kernel chosen. If you are reading this on the docs site, the page shows the saved results and nothing on it can be run.

## What a notebook is, and why research uses one

A **Jupyter notebook** is a file whose name ends in `.ipynb`. It holds a list of **cells**, and there are two kinds you will use. A **Markdown cell** holds formatted text, such as the paragraph you are reading. A **code cell** holds Python, and when it runs, its result (a number, a table or a chart) is stored in the file directly under the code that produced it.

Research uses notebooks because research is done in small steps, and you look at the result of one step before you decide on the next: load a file, look at the first rows, plot a price, run a test. A notebook runs one cell at a time and keeps everything already loaded in memory, so trying a second test on a file that took a minute to load does not load the file again. The finished notebook is also a record of the work, because the explanation, the code and the result it gave are in one document. Every lecture here is written that way.

**Nearest related concept:** a Python **script**, which is a text file ending in `.py` that you run from the terminal with `python file_name.py`. The similarity is that both hold the same Python, use the same libraries and are run by the same interpreter. The difference is in how they run. A script runs from its first line to its last every time, starts with nothing in memory, and shows only what it prints. A notebook runs one cell at a time, keeps every value in memory between cells, and shows each result under its cell. That is why the lectures are notebooks while the library in `systematic/` is a set of `.py` files: you explore in a notebook, and a function that is finished moves into a `.py` file, where it runs the same way every time.

## The file, the editor and the kernel

Three separate things are at work when you run a cell, and most notebook problems come from mixing them up.

| Part | What it is | Where it is |
|---|---|---|
| **The notebook file** | The `.ipynb` file: the cells, and the results saved the last time each one was run | On disk, in the `notebooks` folder |
| **The notebook editor** | The part of VS Code or Cursor that shows a notebook and lets you edit and run its cells. The Jupyter extension adds it | In the editor window on your own computer |
| **The kernel** | A running Python interpreter that executes your code cells and holds every variable you have created | In the memory of the machine, one kernel for each open notebook |

When you run a code cell, the notebook editor sends the code to the kernel, the kernel executes it, and the result is sent back and drawn under the cell. The kernel is the Python of the environment named at the top right of the notebook, which is why the setup guide has you choose the environment there before you run anything.

**JupyterLab** is another program that does the same job. It is started from a terminal with `jupyter lab` and used in a web browser, and it opens the same files with the same kind of kernel and the same keys. Where one of its controls has a different name, this section gives both.

**Nearest related concept:** the Python interpreter that runs a script. The similarity is that a kernel is that same interpreter, with the same installed packages. The difference is how long it lives. The interpreter that runs a script exits when the script ends and its memory is released, while a kernel keeps running, and keeps its variables, until you restart it or close the editor window.

The cell below asks the kernel which Python it is and whether it can find each library the lectures use. Click the cell and press `Shift + Enter`. You do not need to follow its code yet: section 1 explains `import`, and section 3 explains lists and loops.

```python
import sys                                # facts about the Python interpreter that is running this kernel
from importlib.metadata import version    # looks up the installed version of a package by its name

print("Python", sys.version.split()[0])   # the kernel's Python version; the library needs 3.11 or newer

# One line per library the lectures use. A library that is missing stops the cell with an error here.
for package_name in ["numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "matplotlib", "plotly", "numba"]:
    print(package_name, version(package_name))

import systematic                         # this repo's library; it loads only in the environment from the setup guide
print("systematic loaded: this kernel is running in the right environment")
```

**How to read the output.** The first line is the version of the Python that runs this kernel, and it has to be 3.11 or newer. Each line after it is one library and its installed version. If you installed with `pip install -r requirements.txt`, these are the versions listed in the file `constraints.txt`. The last line appears only if this repo's library loads.

**What to look for.** A cell that stops with `PackageNotFoundError` or `ModuleNotFoundError` means the kernel is not running in the environment you built in the setup guide, usually because another Python was chosen as the kernel. Click the kernel name at the top right of the notebook, choose the environment from the setup guide (`.venv` or `systematic`), and run this cell again (setup guide, section 9).

## Running a cell, and what appears under it

To run a code cell, click it and press `Shift + Enter`. The cell runs and the selection moves to the next cell, so pressing `Shift + Enter` repeatedly runs a notebook from top to bottom.

The label at the bottom left of a code cell tells you its state.

| Label | Meaning |
|---|---|
| `[ ]` | The cell has not been run since the kernel started |
| A turning circle or a clock | The cell is running now (the circle), or is waiting for an earlier cell to finish (the clock). JupyterLab shows `[*]:` for both |
| `[3]` | The cell has finished, and it was the third cell this kernel executed. The number is called the **execution count** |

A cell shows two things under it: everything the code passed to `print`, and the value of the last line when that line is an **expression**, which is a piece of code that produces a value. The next cell has one line of each kind.

```python
window_length = 20                    # an assignment: stores 20 under the name window_length and shows nothing
print("printed:", window_length)      # print always shows its value, wherever it is in the cell
window_length * 2                     # the last line is an expression, so the notebook shows its value
```

**How to read the output.** The first line of the cell shows nothing, because an assignment stores a value and produces no result. The second line shows `printed: 20`. The third line shows 40, because it is the last line and it is an expression. If `window_length * 2` were in the middle of the cell, the kernel would still compute 40 and then discard it, so nothing would appear for it. Use `print` to show a value from the middle of a cell. For a table, the lectures use `display(...)`, which draws a pandas table from anywhere in a cell.

Charts work the same way: a chart appears under the cell that draws it. The cell below plots five made-up prices, the same five that sections 6 and 9 use.

```python
import matplotlib.pyplot as plt       # the plotting library; section 1 explains imports

made_up_prices = [100.0, 102.0, 101.0, 104.0, 103.0]   # five made-up prices, one per row

plt.figure(figsize=(6, 3))            # a new empty chart, 6 inches wide and 3 inches tall
plt.plot(made_up_prices, marker="o")  # one point per price, joined by a line; the x axis is the row number, 0 to 4
plt.xticks(range(5))                  # one tick on the x axis for each of the 5 rows
plt.title("Five made-up prices")
plt.xlabel("row")
plt.ylabel("price")
plt.show()                            # draws the chart under this cell
```

## The kernel remembers: why the run order matters

The kernel keeps every name you create until it is restarted. A later cell can use a name from an earlier cell, and that is what lets a notebook work in small steps. The next two cells show it: the first stores two made-up prices, and the second uses them.

```python
first_price = 100.0     # made-up price on the first row
second_price = 103.0    # made-up price on the second row
```

```python
price_change = second_price - first_price   # uses the two names stored by the cell above
price_change
```

**How to read the output.** The second cell shows 3.0, which is $103 - 100$. Neither price is written in that cell. It works because the kernel still holds `first_price` and `second_price` from the cell before it.

This memory has three consequences, and each one explains a problem you will meet.

1. **A cell can only use names that have already been run.** If you open this notebook and run the second cell first, the kernel has no `second_price` yet, and the cell stops with this message:

    ```text
    NameError: name 'second_price' is not defined
    ```

    A `NameError` in a lecture almost always means an earlier cell was skipped.

2. **The kernel holds what was run, which can differ from what is written.** Suppose you change the first cell to `first_price = 90.0` and do not run it again. The page now says 90, the kernel still holds 100, and the second cell still gives 3.0. The same happens when you delete a cell: its names stay in the kernel until a restart. Execution counts that do not increase from the top of the notebook to the bottom are the sign that the cells were run in another order.

3. **Restarting the kernel empties the memory.** In the toolbar at the top of the notebook, **Restart** starts a new kernel with nothing in it, and **Run All** then runs every cell from top to bottom. After that, what the kernel holds is exactly what the notebook says. In JupyterLab one menu item does both: *Kernel, Restart Kernel and Run All Cells*.

**What to look for.** Before you trust a number, or show it to someone, restart the kernel and run all cells. A result that appears only when the cells are run in one particular order, or that depends on a cell you have since deleted, is not a result of the notebook as it is written, and nobody else can reproduce it.

**Nearest related concept:** running a script. The similarity is that both execute the same statements. The difference is that a script always starts from an empty memory and runs in the written order, so its result depends only on the file, while a notebook's result depends on the file and on the history of what was run. Restart followed by Run All removes that history, so the notebook then gives the result a script with the same code would give.

## The controls you will use

A selected cell is in one of two modes. In **edit mode** the cursor is inside the cell and the keys you press are typed into it. In **command mode** the cell is selected but nothing is being typed into it, and single keys act on the whole cell. Press `Esc` to go to command mode and `Enter` to go back to edit mode.

| What you want to do | How |
|---|---|
| Run the cell and move to the next one | `Shift + Enter` |
| Run the cell and stay on it | `Ctrl + Enter` |
| Add a cell above or below | `A` or `B` in command mode |
| Delete the cell | `D` pressed twice in command mode |
| Undo a cell deletion | `Z` in command mode |
| Make the cell a Markdown cell or a code cell | `M` or `Y` in command mode |
| Add a cell with the mouse | **+ Code** or **+ Markdown** in the notebook toolbar |
| Stop a cell that is taking too long | **Interrupt** in the notebook toolbar (JupyterLab menu: *Kernel, Interrupt Kernel*) |
| Empty the memory and run everything | **Restart**, then **Run All**, in the notebook toolbar (JupyterLab menu: *Kernel, Restart Kernel and Run All Cells*) |
| Choose which Python runs the notebook | The kernel name at the top right of the notebook |
| Save the file | `Ctrl + S`, or `Cmd + S` on macOS |

**Saving, and your own copy.** Running a cell changes the results held in the notebook, and saving writes them into the file. VS Code and Cursor save when you press `Ctrl + S`, and a dot on the tab marks a file with unsaved changes, while JupyterLab also saves by itself every couple of minutes. A lecture you have run and saved is therefore no longer the file you downloaded, and that stops the next `git pull` (setup guide, section 11). Work in a copy instead: right-click the lecture in the file list, choose Copy, paste it into a folder of your own, and run the copy (setup guide, section 10).

**Common mistakes (Start here).**

- **Running cells out of order, or skipping one.** The result is a `NameError`, or a number computed from an old value. Restart the kernel and run all cells.
- **Editing a cell without running it again.** The kernel keeps the old value until the cell is run.
- **Waiting a long time on a cell that is still running.** A cell that never finishes is usually a loop that does not end, or a cell queued behind one. Interrupt the kernel from the toolbar.
- **Choosing the wrong kernel.** A kernel that is not the environment from the setup guide runs a Python that does not have the libraries, and the first import fails.
- **Closing the editor window.** This stops every kernel, and their memory is lost. The saved file is not affected, so you open it and run the cells again.

### Check your understanding (Start here)

1. A cell contains the two lines `spread_level = 4.0` and `spread_level + 1`, in that order. What appears under it when it runs? What happens if the two lines are swapped and the kernel has just been restarted?
2. You run every cell of this notebook, then change `first_price = 100.0` to `first_price = 90.0` and run only the cell that computes `price_change`. What does it show, and why?
3. The labels down the left of a notebook read `[5]`, `[2]`, `[7]` from top to bottom. What does that tell you, and what do you do before trusting the results?

---
# Section 1 · Imports

**The problem.** Plain Python has no arrays, no tables and no plots. Those come from **libraries** (also called packages): code other people wrote that you load into your session. Loading one is an **import**.

`import numpy as np` loads numpy and gives it the short name `np`, so you write `np.array(...)` instead of `numpy.array(...)`. `np`, `pd` and `plt` are the names every tutorial and every file in this library uses, so stick with them. `from systematic import data` loads one **module** (one `.py` file, here `systematic/data.py`) from this library, so you can write `data.random_walk(...)`.

```python
import numpy as np                 # arrays of numbers and fast maths on whole arrays
import pandas as pd                # tables (DataFrames) and labelled columns (Series), lecture 00b
import matplotlib.pyplot as plt    # plotting

from systematic import data        # this library's data loaders and synthetic-data generators

%matplotlib inline
print("numpy", np.__version__, "| pandas", pd.__version__)
```

`%matplotlib inline` is a notebook command (not Python) that draws plots under the cell that makes them.

**Common mistake:** running a cell that uses `np` before the import cell has run gives `NameError: name 'np' is not defined`. Run the import cell first, or restart and run all.

---
# Section 2 · Variables and types

**The problem.** A strategy has numbers that mean different things: a price (a decimal), a window length (a whole number), an asset name (text), a yes/no flag ("is this stationary?"). Python stores each kind as a different **type**, and the type decides what operations make sense. Mixing them up gives errors, or worse, silently wrong numbers.

**Prerequisites:** section 1.

A **variable** is a name that refers to a value: `window = 50` makes the name `window` refer to the whole number 50. `=` is assignment, not equality: it computes the right-hand side and gives it the name on the left.

The five types you'll meet:

| Type | What it holds | Example | Where the library uses it |
|---|---|---|---|
| `int` | whole numbers | `window = 50` | window lengths, number of days, levels |
| `float` | decimal numbers (64-bit floating point) | `price = 4321.5` | prices, returns, p-values |
| `str` | text, in quotes | `product = "CROISSANTS"` | asset and column names |
| `bool` | `True` or `False` | `rejects_null = False` | test results, input checks |
| `NoneType` | the single value `None`, "nothing here" | `max_position=None` | optional arguments that are switched off |

```python
window = 50
price = 4321.5
product = "CROISSANTS"
rejects_null = False
max_position = None
for value in (window, price, product, rejects_null, max_position):
    print(repr(value), "has type", type(value).__name__)

print("7 / 2  =", 7 / 2, "  (/ always gives a float)")
print("7 // 2 =", 7 // 2, "    (// rounds down to a whole number)")
print("7 % 2  =", 7 % 2, "    (% is the remainder)")
print("2 ** 3 =", 2 ** 3, "    (** is a power)")
print(f"f-string: {product} mid is {price:.2f}")   # f"..." puts values inside text; :.2f means 2 decimals
print("0.1 + 0.2 =", 0.1 + 0.2)
```

**Read the output.** Each value prints with its type. `7 / 2` is 3.5, a float even though both inputs are ints, while `7 // 2` is 3, because it is floor division and rounds down, and `7 % 2` is 1. The f-string inserts `product` and `price` into the text.

The last line prints `0.30000000000000004`, not 0.3. A `float` stores numbers in binary with about 16 significant digits, and 0.1 has no exact binary representation, so tiny rounding errors appear. That's why code compares floats with a tolerance (`abs(left - right) < 1e-9`, or `np.isclose`) and never with `==`.

**Compared with `int`:** both hold numbers and both support `+ - * /`. An `int` is exact and has no size limit in Python, while a `float` has a rounding error after about 16 digits but can hold fractions and the special values `inf` and `nan` (section 7).

**Common mistakes:** the first is writing `"50"` (a string) where `50` (an int) is meant, so `"50" * 2` gives `"5050"`. The second is testing `if p_value == 0.05`, which fails because of rounding errors.

### Check your understanding (section 2)

1. What are the type and value of `10 / 4` and of `10 // 4`?
2. Why is `0.1 + 0.2 == 0.3` false?

---
# Section 3 · Lists and dicts

**The problem.** Suppose you have 5 products, 5 prices, or a test result with 6 named numbers in it. To hold them you need containers: an ordered sequence (a **list**) and a lookup table from names to values (a **dict**).

**Prerequisites:** section 2.

## 3.1 Lists

A **list** is an ordered sequence in square brackets: `products = ["CROISSANTS", "JAMS", "DJEMBES"]`. These are the facts you need:

- **Indexing from 0.** `products[0]` is the first item, `products[1]` the second, `products[-1]` the last.
- **Slicing** `products[start:stop]` takes items from position `start` up to but **not including** `stop`. `[1:3]` gives positions 1 and 2. Leaving out `start` means 0; leaving out `stop` means "to the end".
- `len(products)` is the number of items; `products.append("X")` adds one at the end.
- A `for` loop runs its indented body once per item.
- A **list comprehension** `[expression for item in items if condition]` builds a new list in one line. `data.load_order_book` uses one to keep only the order-book columns: `[column for column in product_rows.columns if column.startswith(("bid_", "ask_"))]`.

```python
prices_list = [100.0, 102.0, 101.0, 104.0, 103.0]
print("first:", prices_list[0], "| last:", prices_list[-1], "| length:", len(prices_list))
print("slice [1:3]:", prices_list[1:3], "  (positions 1 and 2; 3 is excluded)")
print("slice [:2] :", prices_list[:2], "| slice [3:]:", prices_list[3:])

for position, value in enumerate(prices_list):   # enumerate gives (position, item) pairs
    if value > 101:
        print("position", position, "has price", value)

columns = ["day", "timestamp", "bid_price_1", "ask_price_1", "mid_price"]
book_columns = [column for column in columns if column.startswith(("bid_", "ask_"))]
print("book columns:", book_columns)
print("list + list glues them:", [1, 2] + [3, 4], "| list * 2 repeats:", [1, 2] * 2)
```

**Read the output.** Position 0 holds 100.0 and position $-1$ holds 103.0. `[1:3]` has 2 items, $3 - 1 = 2$, which is the rule for any slice: `stop - start` items. The loop finds positions 1, 3, 4 (prices 102, 104, 103). The comprehension keeps only the two names starting with `bid_` or `ask_`.

The last line matters, because `+` on two lists **joins** them end to end and `*` **repeats** them. A list is a container rather than a vector of numbers, so maths on lists doesn't do what maths on prices should. That's what numpy is for (section 5).

## 3.2 Dicts

A **dict** maps **keys** to **values**: `weights = {"CROISSANTS": 6, "JAMS": 3, "DJEMBES": 1}`. `weights["JAMS"]` looks up the value 3 by its key. `.items()` gives `(key, value)` pairs, `.keys()` the keys, and `"JAMS" in weights` checks if a key exists.

The library uses dicts in two places you'll touch constantly:

- **Every statistical test returns a dict** of named results, at least `{"stat", "p_value", "verdict"}`. You read it with `result["p_value"]`.
- **Basket weights** are a dict from component name to units, e.g. `signals.basket_spread(prices, {"CROISSANTS": 6, "JAMS": 3, "DJEMBES": 1}, etf_column="PICNIC_BASKET1")`. Its body loops over `weights.items()`.

```python
basket_weights = {"CROISSANTS": 6, "JAMS": 3, "DJEMBES": 1}
component_mids = {"CROISSANTS": 4321.5, "JAMS": 6632.0, "DJEMBES": 13493.5}
print("units of JAMS:", basket_weights["JAMS"])

fair_value = 0.0
for component_name, units in basket_weights.items():
    fair_value = fair_value + units * component_mids[component_name]
print("fair value of one basket:", fair_value)

test_result = {"stat": -1.09, "p_value": 0.719, "verdict": "can't reject the unit root"}
print("p-value:", test_result["p_value"], "| keys:", list(test_result.keys()))
print("'sharpe' in test_result?", "sharpe" in test_result)
```

**Check by hand:** $6 \times 4{,}321.5 + 3 \times 6{,}632 + 1 \times 13{,}493.5 = 25{,}929 + 19{,}896 + 13{,}493.5 = 59{,}318.5$. That's the fair value of PICNIC_BASKET1 at the first timestamp of the sample (lecture 01, section 8). The `test_result` dict has the shape every library test returns; the numbers are the ones `adf_test` gives for the basket premium in lecture 01.

**Compared with a list:** both are containers you can loop over. A list is looked up by **position** (0, 1, 2, ...); a dict by **key** (a name). Use a dict when the items have names that mean something.

**Common mistakes:** `test_result["pvalue"]` uses the wrong key and raises `KeyError`, so print `.keys()` to see the right spelling. And `second = first` for lists or dicts doesn't copy, because both names then refer to the same object, so `second.append(5)` changes `first` too. Use `first.copy()` when you need a separate one.

### Check your understanding (section 3)

1. `values = [5, 6, 7, 8, 9]`. What are `values[1:4]`, `values[-2]` and `len(values[2:])`?
2. Write the dict lookup that gets the verdict out of a test result called `adf_result`.
3. What does `[1, 2] + [3, 4]` give, and why isn't it `[4, 6]`?

---
# Section 4 · Functions

**The problem.** Computing returns, a spread or a z-score once is a few lines. Computing it for 5 products and 3 window lengths means copying those lines 15 times, and a bug fixed in one copy stays in the other 14. A **function** packages the lines once under a name, with the varying parts as **arguments**.

**Prerequisites:** sections 2 and 3.

The parts of a function definition:

```python
def simple_return(prices, periods=1):
    """Percent change from `periods` rows ago to now."""
    return prices[periods:] / prices[:-periods] - 1
```

- `def` starts it; `simple_return` is its name.
- `prices` is a **required argument**: you must pass it. `periods=1` is an argument with a **default**: if you don't pass it, it is 1.
- The indented lines are the **body**; they run every time the function is **called**.
- The text in triple quotes is the **docstring**: documentation the function carries with it. `help(simple_return)` prints it. Every public function in this library has one with the same sections (Args, Returns, When it breaks, ...).
- `return` ends the function and hands back a value. A function with no `return` gives back `None`.

You call it with **positional** arguments (matched by order) or **keyword** arguments (matched by name): `simple_return(prices, 2)` and `simple_return(prices, periods=2)` are the same call. The library's docs use keyword arguments for anything optional, e.g. `zscore(spread, window=50)`, because the call then says what each number means.

```python
def simple_return(prices, periods=1):
    """Percent change from `periods` rows ago to now."""
    # prices[periods:] is "now" for every row that has a row `periods` back; prices[:-periods] is "then".
    return prices[periods:] / prices[:-periods] - 1


price_array = np.array([100.0, 102.0, 101.0, 104.0, 103.0])
print("periods=1:", simple_return(price_array).round(6))
print("periods=2:", simple_return(price_array, periods=2).round(6))
help(simple_return)
```

**Check by hand:** with `periods=1` the returns are $102/100 - 1 = 0.02$, $101/102 - 1 = -0.009804$, $104/101 - 1 = 0.029703$ and $103/104 - 1 = -0.009615$. With `periods=2`: $101/100 - 1 = 0.01$, $104/102 - 1 = 0.019608$, $103/101 - 1 = 0.019802$. The slicing is explained in section 6.

**Why stat arb needs it:** the library is a set of functions with plain inputs and outputs (`docs/conventions.md`). You'll copy their **bodies** into your own code, so knowing what a body is (the indented lines after `def`) is the point of this section.

**Common mistakes:** forgetting `return`, so the function computes the answer and then gives back `None`. And using a list or dict as a default (`def f(seen=[])`), which goes wrong because the default is created once, so every call shares the same list. Use `None` as the default and create the list inside.

### Check your understanding (section 4)

1. What does a function give back if its body has no `return`?
2. Write the call that computes 3-row returns with `simple_return` using a keyword argument.

---
# Section 5 · numpy arrays

**The problem.** Section 3 showed that `+` on lists glues them together. For prices you need `+` to add element by element, and you need it fast on 2,000 or 2 million numbers. A **numpy array** is a block of numbers, all of the same type, stored side by side in memory, with maths operators that work element by element.

**Prerequisites:** sections 2 and 3.

- `np.array([100.0, 102.0, 101.0])` builds an array from a list.
- `.dtype` is the type of every element: `float64` (64-bit floats) for prices, `int64` for whole numbers, `bool` for masks.
- `.shape` is the size along each axis: `(5,)` for 5 numbers in a row, `(5, 2)` for a table of 5 rows and 2 columns.
- Indexing and slicing work as for lists (0-based, end excluded). A 2D array takes one index per axis: `table[row, column]`.
- On a 2D array, `axis=0` means "down the rows" (one answer per column) and `axis=1` means "across the columns" (one answer per row).

```python
price_array = np.array([100.0, 102.0, 101.0, 104.0, 103.0])
print(price_array, "| dtype:", price_array.dtype, "| shape:", price_array.shape)
print("price_array[1:3]:", price_array[1:3], "| price_array[-1]:", price_array[-1])

pair_table = np.array([
    [100.0, 50.0],
    [101.0, 50.4],
    [102.5, 51.3],
])                                     # 3 rows (timestamps), 2 columns (assets A and B)
print("shape:", pair_table.shape)
print("row 1, column 0:", pair_table[1, 0])
print("column 1 (asset B):", pair_table[:, 1])        # ':' means every row
print("mean of each column (axis=0):", pair_table.mean(axis=0))
print("sum of each row (axis=1):   ", pair_table.sum(axis=1))
print("integer array dtype:", np.array([1, 2, 3]).dtype)
```

**Read the output.** `pair_table[1, 0]` is row 1, column 0, which is 101.0. `pair_table[:, 1]` is all of column 1: 50.0, 50.4, 51.3. The column means are $(100 + 101 + 102.5)/3 = 101.1667$ and $(50 + 50.4 + 51.3)/3 = 50.5667$; the row sums are 150, 151.4, 153.8.

**Compared with a list:** both are ordered and indexed from 0. A list can hold mixed types and its `+` concatenates, while an array holds one type and its `+` adds element by element. An array also knows its shape, so a table is one object instead of a list of lists.

**Common mistake:** mixing up `axis=0` and `axis=1`. `axis=0` collapses the rows and gives one number per **column**. On a prices table (rows = time, columns = assets), `mean(axis=0)` is each asset's average price and `sum(axis=1)` is a total across assets at each time.

### Check your understanding (section 5)

1. What is the shape of a table with 2,000 timestamps and 5 assets?
2. For `pair_table` above, what is `pair_table[2, 1]`?

---
# Section 6 · Vectorised maths

**The problem.** Computing 1,999 returns with a `for` loop takes 4 lines, runs slowly, and has an index (`prices[i] / prices[i-1]`) that is easy to get wrong by one position. **Vectorised** maths writes the whole calculation as one expression on whole arrays, and numpy runs the loop internally, in compiled code.

**Prerequisites:** section 5.

## 6.1 Element by element, and with a single number

An operation between two arrays of the same shape is applied to each pair of elements: `[1, 2] * [3, 4]` is `[3, 8]`. An operation between an array and a single number applies the number to every element: `prices * 2` doubles each price. (Applying a smaller shape across a bigger one is called **broadcasting**.) Comparisons work the same way and give a `bool` array.

## 6.2 Returns in one line

The **simple return** at step $t$ is the price change as a fraction of the previous price:

$$
r_t = \frac{p_t}{p_{t-1}} - 1, \qquad t = 1, \dots, N-1
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $p_t$ | price at step $t$ | element $t$ of the price array (0-based) | 100 to 104 in the example |
| $N$ | number of prices | `len(prices)` | 5 here, 2,000 in the Prosperity sample |
| $r_t$ | simple return | fractional change from $t-1$ to $t$ | $-0.0098$ to $0.0297$ here |

To compute every $r_t$ at once you need two arrays lined up so that element $k$ of one is $p_t$ and element $k$ of the other is $p_{t-1}$. `prices[1:]` is $p_1, \dots, p_{N-1}$ ("today" for each return) and `prices[:-1]` is $p_0, \dots, p_{N-2}$ ("yesterday"). Both have $N - 1$ elements, and dividing them element by element gives all $N - 1$ returns. That slicing is what `simple_return` in section 4 does. There are $N - 1$ returns for $N$ prices, because $p_0$ has no previous price.

## 6.3 Mean and standard deviation

$$
\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i, \qquad s = \sqrt{\frac{1}{n - \text{ddof}}\sum_{i=1}^{n} (x_i - \bar{x})^2}
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $x_i$ | the $i$-th value | one element of the array | the prices 100 to 104 |
| $n$ | number of values | `len(x)` | 5 |
| $\bar{x}$ | mean | sum divided by $n$, `np.mean` | 102 |
| $s$ | standard deviation | typical distance from the mean, `np.std` | 1.4142 with `ddof=0`, 1.5811 with `ddof=1` |
| ddof | delta degrees of freedom | how much to subtract from $n$ in the divisor | numpy default 0, pandas default 1 |

`np.std` divides by $n$ (`ddof=0`). pandas, and the Sharpe ratio in `backtest.performance_metrics`, divide by $n - 1$ (`ddof=1`), because the deviations are measured from $\bar{x}$, which was fitted from the same numbers, and that makes them smaller on average by a factor $(n-1)/n$; lecture 00b, section 4.3, derives it. Always pass `ddof` explicitly when you mix numpy and pandas.

```python
prices = np.array([100.0, 102.0, 101.0, 104.0, 103.0])

print("prices * 2        :", prices * 2)
print("prices - prices[0]:", prices - prices[0])        # one number broadcast across the array
print("today  prices[1:] :", prices[1:])
print("before prices[:-1]:", prices[:-1])
returns = prices[1:] / prices[:-1] - 1                  # r_t = p_t / p_(t-1) - 1, all at once
print("returns           :", returns.round(6))

print("mean:", prices.mean(), "| std ddof=0:", round(np.std(prices), 4), "| std ddof=1:", round(np.std(prices, ddof=1), 4))

is_high = prices > 101                                  # comparison -> bool array
print("prices > 101:", is_high, "| prices[is_high]:", prices[is_high], "| count:", is_high.sum())
print("np.where(prices > 101, 1, -1):", np.where(prices > 101, 1, -1))
print("np.log(prices[1:] / prices[:-1]):", np.log(prices[1:] / prices[:-1]).round(6))
print("np.cumsum(returns):", np.cumsum(returns).round(6))
```

**Check by hand.**

- Returns: $102/100 - 1 = 0.02$, $101/102 - 1 = -0.009804$, $104/101 - 1 = 0.029703$, $103/104 - 1 = -0.009615$.
- Mean: $(100 + 102 + 101 + 104 + 103)/5 = 510/5 = 102$. Deviations $-2, 0, -1, 2, 1$; squares add to 10. With `ddof=0`: $\sqrt{10/5} = \sqrt{2} = 1.4142$. With `ddof=1`: $\sqrt{10/4} = 1.5811$.
- `prices > 101` is `False, True, False, True, True`. Using it inside brackets keeps the `True` positions (**boolean indexing**): 102, 104, 103. `True` counts as 1 in a sum, so `.sum()` is 3.
- `np.where(condition, a, b)` picks `a` where the condition is `True` and `b` elsewhere: $-1, 1, -1, 1, 1$.
- `np.log` of each price ratio gives the **log returns**, $\ln(1.02) = 0.019803$ and so on: slightly below the simple returns, by about $r_t^2/2$.
- `np.cumsum` gives running totals: $0.02$, $0.02 - 0.009804 = 0.010196$, and so on. The library builds equity from PnL this way (`pnl.cumsum()` in `backtest`).

**Where the library uses these:** `np.where` and boolean masks in `orderbook.vwap_mid`; `np.log` in `signals.log_returns`; `np.sqrt` to annualise the Sharpe ratio; `np.cumsum` in `data.random_walk` (section 8).

**Compared with a `for` loop:** both compute the same numbers. The loop states each step and its index, while the vectorised version states the whole calculation and lets numpy run the steps, which is about 100 times faster on large arrays and leaves no index to get wrong.

**Common mistake:** misaligned slices. `prices[1:] / prices[1:] - 1` is all zeros, and `prices[2:] / prices[:-1]` raises an error because the shapes differ (3 vs 4). Write out which element of each array is $p_t$ and which is $p_{t-1}$ before you slice.

### Check your understanding (section 6)

1. For prices $50, 55, 44$, compute the two simple returns by hand.
2. Why are there $N - 1$ returns for $N$ prices?
3. For the values $2, 4, 6$, compute the std with `ddof=0` and with `ddof=1`.

---
# Section 7 · `np.nan`: missing values

**The problem.** Real data has holes. In the Prosperity order book a second bid level exists in only 20.3% of snapshots, so the other 79.7% have nothing there. The first return has no previous price. A 50-row rolling average has no value for the first 49 rows. All of these need a marker that means "no number here", and the marker has to stop you from computing with it by accident.

**Prerequisites:** sections 2 and 6.

That marker is `np.nan` ("not a number"), a special `float` value defined by the IEEE floating-point standard that all computers use. It follows four rules:

1. **It spreads.** Any arithmetic with NaN gives NaN: $\text{NaN} + 1 = \text{NaN}$, and the mean of an array containing NaN is NaN. A missing input gives a missing output instead of a wrong number.
2. **It isn't equal to anything, itself included.** `np.nan == np.nan` is `False`. So you detect it with `np.isnan(values)`, never with `== np.nan`.
3. **It is a float.** An `int` array can't hold it; putting NaN into whole-number data turns the whole array into `float64`. That's why `data.load_order_book` converts volumes to floats.
4. **numpy has NaN-skipping versions** of its statistics: `np.nanmean`, `np.nanstd`, `np.nansum`. pandas statistics skip NaN by default (lecture 00b, section 3).

```python
quotes = np.array([100.0, np.nan, 101.0, np.nan, 103.0])
print("quotes + 1       :", quotes + 1)
print("np.mean(quotes)  :", np.mean(quotes))
print("np.nanmean(quotes):", np.nanmean(quotes))
print("np.nan == np.nan :", np.nan == np.nan)
print("quotes == np.nan :", quotes == np.nan)
print("np.isnan(quotes) :", np.isnan(quotes), "| how many missing:", np.isnan(quotes).sum())
print("quotes without NaN:", quotes[~np.isnan(quotes)])     # ~ flips True and False
print("dtype after adding NaN to whole numbers:", np.array([1, 2, np.nan]).dtype)
with np.errstate(divide="ignore"):          # switch off the divide-by-zero warning for this one line
    print("1 / 0.0 in numpy:", np.array([1.0]) / np.array([0.0]), "(inf, a different special value)")
```

**Read the output.** `quotes + 1` keeps the NaNs in place. `np.mean` is NaN; `np.nanmean` skips the two NaNs and gives $(100 + 101 + 103)/3 = 101.3333$. `quotes == np.nan` is all `False`, even at positions 1 and 3, while `np.isnan` finds both. `~np.isnan(quotes)` keeps the 3 real values. Dividing by zero gives `inf` (infinity), not NaN, and numpy normally also prints a `RuntimeWarning`, which the cell switches off for that one line with `np.errstate` so the output stays readable. That's why library functions like `orderbook.book_imbalance` turn a zero denominator into NaN before dividing.

**Compared with `None`:** both mean "nothing here". `None` is a Python object that numpy can't do maths with (an array containing it becomes an array of generic objects); `np.nan` is a float, so arrays stay fast and maths on them still runs, giving NaN where data is missing.

**Common mistake:** replacing NaN with 0 to make an error go away. A missing price is unknown, not 0; filling it with 0 creates a fake 100% crash in the returns. Lecture 00b, section 3.2, covers which fill is right when.

### Check your understanding (section 7)

1. What is `np.nansum(np.array([1.0, np.nan, 2.0]))`, and what is `np.sum` of the same array?
2. Why does `values == np.nan` never find missing values?

---
# Section 8 · Random numbers with a seed

**The problem.** Every method in this course is first tested on **synthetic** data: data we simulate, so we know the right answer (a random walk has no edge; an OU process has a planted half-life). That needs random numbers, but a notebook whose numbers change every run can't be checked, because a quoted p-value would be wrong on the next run. The fix is a **seed**.

**Prerequisites:** sections 5 and 6.

## 8.1 Generators and seeds

A computer's random numbers come from a **pseudo-random number generator**: a deterministic algorithm that produces a sequence that passes statistical tests for randomness. The **seed** is the number the sequence starts from. The same seed gives the same sequence on every machine and every run.

`np.random.default_rng(seed)` creates a generator. `generator.normal(mean, std, size)` draws `size` numbers from a **normal distribution** (the bell curve) with that mean and standard deviation. About 68% of draws land within 1 std of the mean and about 95% within 2.

## 8.2 A random walk

A **random walk** is a price built by adding independent random steps:

$$
p_t = p_0 + \sum_{k=1}^{t} \varepsilon_k, \qquad \varepsilon_k \sim \mathcal{N}(0, \sigma^2)
$$

| Symbol | Name | What it is | Typical value here |
|---|---|---|---|
| $p_0$ | start price | the level before any step | 100 (`start` in `data.random_walk`) |
| $\varepsilon_k$ | step $k$ | the random change at step $k$, independent of every other step | $\pm 1$ or so |
| $\sigma$ | step size | standard deviation of each step | 1 (`vol` in `data.random_walk`) |
| $\mathcal{N}(0, \sigma^2)$ | normal distribution | mean 0, variance $\sigma^2$; $\sim$ reads "is drawn from" | |

The sum $\sum_{k=1}^{t} \varepsilon_k$ is exactly `np.cumsum(steps)` when element 0 of `steps` is 0: element $t$ of the cumulative sum is then the total of steps 1 to $t$, and element 0 is $p_0$ itself. That is why the library sets the first draw to 0. Because each step is independent of the past, the walk has no level it returns to. It is the "no edge" benchmark: a mean-reversion test that finds an effect in a random walk is broken.

`data.random_walk` is this formula:

```python
random_generator = np.random.default_rng(seed)
price_changes = random_generator.normal(0.0, vol, size=n_steps)
price_changes[0] = 0.0  # so the first price is exactly `start`
return pd.Series(start + np.cumsum(price_changes), name="random_walk")
```

```python
generator_a = np.random.default_rng(0)
generator_b = np.random.default_rng(0)       # same seed
generator_c = np.random.default_rng(1)       # different seed
print("seed 0:", generator_a.normal(0.0, 1.0, size=4).round(4))
print("seed 0:", generator_b.normal(0.0, 1.0, size=4).round(4), " <- identical")
print("seed 1:", generator_c.normal(0.0, 1.0, size=4).round(4), " <- different")

steps = np.array([0.5, -1.0, 2.0, -0.5])
print("random walk by hand from 100:", 100 + np.cumsum(steps))

step_generator = np.random.default_rng(0)
random_steps = step_generator.normal(0.0, 1.0, size=500)
random_steps[0] = 0.0                       # element 0 is p_0 itself, so no step before it
my_walk = 100 + np.cumsum(random_steps)
library_walk = data.random_walk(500, start=100.0, vol=1.0, seed=0)
print("my walk equals data.random_walk:", np.allclose(my_walk, library_walk.to_numpy()))
print("fraction of steps within 1 std:", np.mean(np.abs(random_steps) < 1), "| within 2 std:", np.mean(np.abs(random_steps) < 2))
```

**Read the output.** The two seed-0 generators give the same 4 numbers; seed 1 gives different ones. The hand walk with steps $0.5, -1, 2, -0.5$ goes $100.5, 99.5, 101.5, 101$: each value is the previous one plus the next step. Our 500-step walk matches `data.random_walk` exactly because it uses the same seed and the same formula. Of the 500 draws, 66% are within 1 standard deviation and 95.8% within 2, close to the 68% and 95% the normal distribution predicts.

```python
walks = pd.DataFrame({f"seed {seed}": data.random_walk(500, seed=seed) for seed in range(4)})
chart = walks.plot(figsize=(10, 3), title="Four random walks: same rule, different seeds")
chart.set_xlabel("step");
```

**How to read it.** Four walks from the same rule wander off in different directions and don't come back to 100. Some of them look like they trend, some look like they mean-revert for a while. None of that is real: by construction there is nothing to predict. Lecture 02a builds tests that say so.

**Common mistakes:** (1) no seed, so every rerun changes every number in the notebook; (2) the old global `np.random.seed(0)` style, which any other code calling `np.random` can disturb; the library always uses its own `default_rng(seed)`; (3) reusing one seed for two series that are meant to be independent, which makes them identical.

### Check your understanding (section 8)

1. Steps $1, 1, -3$ from a start of 10. Write out the random walk.
2. Why does every synthetic-data function in `systematic.data` take a `seed` argument?
3. What does `np.random.default_rng(5).normal(0, 1, 3)` give if you run it twice?

---
# Section 9 · Preview: pandas

numpy arrays have no labels: element 3 is "the fourth number", not "the price at timestamp 300". When two price arrays come from different files and one is missing a timestamp, numpy pairs the wrong rows without an error. **pandas** adds labels: a **Series** is a numpy array plus an **index** (one label per value, usually the time), and a **DataFrame** is several Series sharing one index (one column per asset). Arithmetic between pandas objects matches rows by label.

Every function in the library takes and returns pandas objects, so lecture 00b is a full lecture on pandas: every operation the library uses, what it computes, a tiny example and the common mistake. Here are the three you'll see most, on the same 5 prices as section 6:

```python
from IPython.display import display

price_series = pd.Series([100.0, 102.0, 101.0, 104.0, 103.0], index=[0, 100, 200, 300, 400], name="price")
display(pd.DataFrame({
    "price": price_series,
    "shift(1): previous": price_series.shift(1),
    "pct_change(): return": price_series.pct_change().round(6),
    "rolling(3).mean()": price_series.rolling(3).mean().round(4),
}))
```

The index (0, 100, ..., 400) is the timestamp. `shift(1)` puts the previous price on each row, `pct_change()` is the same return as section 6 but kept on the same timestamps (with NaN in the first row instead of a shorter array), and `rolling(3).mean()` is the average of the current and 2 previous prices. Lecture 00b explains each of these and about 50 more.

---
## Common mistakes

- **Running cells out of order.** A name defined in a later cell doesn't exist yet. Restart and run all when in doubt.
- **Comparing floats with `==`.** Use a tolerance (`np.isclose`).
- **List maths.** `+` on lists concatenates; convert to `np.array` for element-by-element maths.
- **Off-by-one slices.** `[start:stop]` excludes `stop`; returns need `prices[1:]` over `prices[:-1]`.
- **`ddof`.** `np.std` divides by $n$, pandas by $n - 1$.
- **Detecting NaN with `==`.** Use `np.isnan` (numpy) or `.isna()` (pandas).
- **No seed.** Unseeded random numbers make every quoted result unreproducible.

## Summary

- A notebook is a file of Markdown cells and code cells. A kernel executes the code cells and keeps every name in memory until it is restarted, so results depend on the order the cells were run in. Restarting the kernel and running all cells makes the results match the code as written.
- Values have types: `int`, `float`, `str`, `bool`, `None`. Floats carry rounding errors after about 16 digits.
- Lists are indexed by position from 0 and sliced with the end excluded; dicts are looked up by key, and every library test returns a dict.
- A function has arguments (some with defaults), a body, a docstring and a `return`; the library is a set of such functions whose bodies you will copy.
- A numpy array holds one type, has a shape, and does maths element by element; `axis=0` collapses rows, `axis=1` columns.
- Simple returns are `prices[1:] / prices[:-1] - 1`: $N - 1$ returns from $N$ prices. Means, stds (mind `ddof`), masks, `np.where`, `np.log` and `np.cumsum` are one call each.
- `np.nan` marks missing values, spreads through arithmetic, isn't equal to itself, and is detected with `np.isnan`.
- `np.random.default_rng(seed)` makes reproducible random numbers; `start + np.cumsum(steps)` is a random walk, the no-edge benchmark.

## Answers

**Start here.** (1) 5.0, the value of the last line. With the lines swapped, the cell stops with a `NameError`, because `spread_level + 1` runs before the name exists. (2) 3.0. The kernel still holds 100.0 for `first_price`, because the edited cell was not run again. (3) The cells were not run in the written order: the second cell ran before the first. Restart the kernel and run all cells.

**Section 2.** (1) `10 / 4` is the float 2.5; `10 // 4` is the int 2. (2) 0.1 and 0.2 have no exact binary representation, so their float sum is 0.30000000000000004, which differs from the float nearest 0.3.

**Section 3.** (1) `[6, 7, 8]`, `8`, and 3 (the list `[7, 8, 9]`). (2) `adf_result["verdict"]`. (3) `[1, 2, 3, 4]`: `+` on lists concatenates. Element-wise addition needs numpy arrays.

**Section 4.** (1) `None`. (2) `simple_return(price_array, periods=3)`.

**Section 5.** (1) `(2000, 5)`. (2) 51.3.

**Section 6.** (1) $55/50 - 1 = 0.1$ and $44/55 - 1 = -0.2$. (2) Each return needs a previous price, and the first price has none. (3) Mean 4, squared deviations $4 + 0 + 4 = 8$. `ddof=0`: $\sqrt{8/3} = 1.633$. `ddof=1`: $\sqrt{8/2} = 2$.

**Section 7.** (1) `np.nansum` gives 3.0; `np.sum` gives NaN. (2) NaN is defined to be unequal to every value, itself included, so every comparison with it is `False`.

**Section 8.** (1) $11, 12, 9$. (2) So every test and notebook that uses synthetic data gets the same numbers on every run and on every machine, and the numbers quoted in the text stay correct. (3) The same 3 numbers both times, because the generator starts from the same seed.

Next: lecture 00b, pandas crash course