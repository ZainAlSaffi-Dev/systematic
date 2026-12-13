# Using this library with an AI assistant

A **language model** (an LLM, for example Claude or ChatGPT) writes its answer from two sources: the text it was trained on, and the text placed in front of it in the current conversation. The second source is called the **context**. This library is small and recent, so a model has little or none of it in its training text. A model asked about `systematic` with no context can write function names that do not exist. The files on this page put the library into the context, so the model reads the real function names, the rules and the findings before it answers.

Context matches training text in purpose, since the model draws on both. It differs in two ways, because you choose the context for each conversation and its size is limited. The limit is called the **context window** and it is counted in **tokens**. A token is the unit a model splits text into, about four characters of English.

Use these files only if the rules of your project allow AI help.

## The three files

| File | Size | What it holds |
|---|---|---|
| [llms.txt](https://zainalsaffi-dev.github.io/systematic/llms.txt) | about 2,000 tokens | An index. One line per lecture and docs page, each with a link to that page as Markdown text. |
| [llms-small.txt](https://zainalsaffi-dev.github.io/systematic/llms-small.txt) | about 30,000 tokens | The rules of the library, a digest of every lecture, the name and arguments of every function, the three cheat sheets and the glossary. |
| [llms-full.txt](https://zainalsaffi-dev.github.io/systematic/llms-full.txt) | about 540,000 tokens | Every lecture in full (text and code, without outputs and charts), every docs page and all the library source. |

A **digest** is a summary of one lecture in a fixed layout: the terms, the method as numbered steps, a code example that runs, the cases where the method breaks, and what the lecture found on its data.

`llms.txt` is a naming convention from [llmstxt.org](https://llmstxt.org/): a Markdown file at the root of a website, written for a language model to read. It matches `robots.txt` in form, since both are a text file with a fixed name at the root of a site that a program reads. It differs in content, because `robots.txt` lists the pages a crawler may fetch, while `llms.txt` summarises the site and links to its pages as text.

The files are built from the lectures and the source code every time the site is published, so they match the site.

## Which file to use

| You are using | Give it | Why |
|---|---|---|
| A chat assistant where you paste text or attach a file | `llms-small.txt` | It is small enough to paste whole and leaves room for your question and your code. |
| A coding agent that can open web pages (Claude Code, Cursor) | The address of `llms.txt` | The agent reads the index and fetches only the lecture it needs. |
| A tool that stores documents and looks up the matching passages (this is called **retrieval**) | `llms-full.txt` | It is larger than the context window of most models, so it is stored and searched, not pasted. |

## Getting a file

On the machine you work on, download it into the current folder:

```bash
curl -O https://zainalsaffi-dev.github.io/systematic/llms-small.txt
```

With no internet access, build the same files from your copy of the repository. This needs the docs install, `pip install -e ".[docs]"`, and writes into a new folder called `llms_out`:

```bash
python scripts/build_llms.py llms_out
```

## What to ask

Attach or paste `llms-small.txt`, then describe your data and your task:

```text
The attached file describes a Python library called systematic.
Use only functions that appear in it, and name every variable after what it is.

My data: a CSV with one row per minute and the columns time, bid and ask for two assets.
My task: test whether the two mid prices are cointegrated, then backtest a z-score rule on the spread.
```

## Check the answer

A model with the right context can still write code that is wrong, so check every answer in three ways:

1. **Run the code.** A function name that is not in the [API reference](api/data.md) is an error in the answer.
2. **Look for look-ahead bias**, which means a decision that uses data from after the time of the decision. The position at row $t$ may use rows up to $t$ only, and `backtest.run_backtest` already shifts positions by one row. Lecture 06 has the details.
3. **Repeat the checks the lectures teach.** Run the method on made-up data with a planted answer, then on data with no effect, then on your real data.

## As a skill in Claude Code

A **skill** is a folder that holds a file named `SKILL.md`. The file starts with a name and a description. Claude Code reads the description of every installed skill when a session starts, and loads the rest of the folder when a task matches the description. A skill matches a pasted file in effect, since both put the same text into the context. It differs in timing, because a pasted file is in the context for the whole conversation, while a skill is loaded only in a conversation whose task matches, so it uses no tokens in the others.

Make the folder and download the file into it:

```bash
mkdir -p ~/.claude/skills/systematic
```

```bash
curl -o ~/.claude/skills/systematic/llms-small.txt https://zainalsaffi-dev.github.io/systematic/llms-small.txt
```

Then create `~/.claude/skills/systematic/SKILL.md` with this content:

```markdown
---
name: systematic
description: Use when writing or reviewing statistical arbitrage code with the systematic Python library (statistical tests, pairs and basket strategies, backtesting, validation).
---

Read `llms-small.txt` in this folder before answering. Use only the functions it lists.
Follow its rules. A position at a row uses data up to that row only. A time series is never shuffled.
Every parameter is fitted on the training part only.
Do not claim more than its section "What the lectures found" does.
```

## Through Context7

**Context7** is a service that indexes the documentation of public code repositories and returns the matching passages to a coding assistant that asks for them. It reads the Markdown, text and notebook files of a repository. It matches `llms-full.txt` with a retrieval tool in effect, since both return only the passages that match a question. It differs in where the index is kept. Context7 keeps it on its own servers and the assistant queries it over the network, while with `llms-full.txt` you keep the file yourself.

A public repository is added at [context7.com/add-library](https://context7.com/add-library) by pasting its GitHub address. It is then available under a library ID of the form `/org/project`.
