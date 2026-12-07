# Attribution

**Team:** ERF developers (https://github.com/erf-model)

**Author:** Ann Almgren (LBNL)

**Upstream:** maintained in erftools,
https://github.com/erf-model/erftools/tree/main/skills/erf-reanalysis-data, together with
the commands it uses. erftools' tests check that every command and option the skill names
exists.

Written by Claude Code (Anthropic), at the author's direction. The author approved the
description of each change, but has not yet reviewed the files themselves line by line.
The skill was checked by automated tests (see `tests/skills/`) and by four trial runs of
fresh agents.

Licensed under ERF's license, BSD-3-Clause-LBNL: see `LICENSE.md` and `copyright.txt` at the
root of erftools.

Skills included:
- `erf-reanalysis-data`: find and download ERA5, GFS or HRRR data for an ERF run, convert it
  with erftools or WPS, and write the inputs lines that connect ERF to the files.
