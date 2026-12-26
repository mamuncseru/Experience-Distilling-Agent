# Tutorials

Four hands-on walkthroughs in the order the system is built. All four run on a
laptop CPU in seconds — no GPU, no network and no model download required.

| # | Tutorial | You will learn | Time |
| --- | --- | --- | --- |
| 01 | [Meet the rig](meet-the-rig.md) | Drive the simulated instrument, trip a silent hidden rule, and use the channel-0 calibration tone | 10 min |
| 02 | [Tasks, tiers and the discriminative check](tasks-and-tiers.md) | Inspect all four splits and verify by execution that every silent rule is fatal where active | 10 min |
| 03 | [Anatomy of a skill](anatomy-of-a-skill.md) | Watch the variant gate reject a memorized constant, reject a trivial wrapper, and deduplicate by AST | 15 min |
| 04 | [Run an experiment cell offline](experiment-cell.md) | Run arms through the frozen-probe runner with the reference backend and build a derived report | 15 min |

All snippets assume you are at the repository root with `src/` on your Python
path:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```
