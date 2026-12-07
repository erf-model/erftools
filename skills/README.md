# Agent skills

These are [Agent Skills](https://agentskills.io): instructions that let an AI coding agent
(Claude Code, Codex, Cursor, Gemini CLI and others) use erftools for a task. Each skill is a
directory with a `SKILL.md` file. The data handling is done by erftools' own commands, not by
code in the skill.

| Skill | What it does |
|---|---|
| [erf-reanalysis-data](erf-reanalysis-data/SKILL.md) | Find and download ERA5, GFS or HRRR data for an ERF run, convert it, and write the inputs lines that connect ERF to the files |

## Using one

Install erftools (`pip install "erftools[grib]"`). Then link the skill's directory into the
agent's skills directory:

```shell
ln -s "$PWD/skills/erf-reanalysis-data" ~/.claude/skills/erf-reanalysis-data    # Claude Code
ln -s "$PWD/skills/erf-reanalysis-data" ~/.agents/skills/erf-reanalysis-data    # Codex, Cursor, Gemini CLI
```

Then ask, for example, "set up an ERF run of Hurricane Laura from ERA5, starting 2020-08-26
00 UTC, with 3-hourly forcing for 72 hours".

## Keeping them right

`tests/skills/` checks:
- that each skill follows the Agent Skills format;
- that every erftools command and option it names exists;
- that its scripts work.

Two more checks run when asked:
- `ERF_HOME=<an ERF checkout>` also checks that every ERF input it names is in ERF;
- `ERFTOOLS_NETWORK_TESTS=1` also asks the data archives.

When a command changes, update the skill in the same pull request.
