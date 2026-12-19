# RetrievalLab Agent Skills (HW3 bonus)

These repository-scoped Agent Skills use the standard SKILL.md format and the
Codex-discoverable `.agents/skills/` directory. They package existing research
workflows rather than changing the benchmark or requiring paid model APIs.

| Skill | Workflow | Success evidence |
| --- | --- | --- |
| [run-experiment](run-experiment/SKILL.md) | Execute the fixed SciFact benchmark | Six result files, metrics, device and test status |
| [audit-results](audit-results/SKILL.md) | Audit rankings and recorded metrics from qrels | Explicit pass/fail and limitations, no GPU inference |
| [generate-figures](generate-figures/SKILL.md) | Recreate the manuscript values and vector CI plot | Valid results.tex and overlap_ci.pdf |
| [build-paper](build-paper/SKILL.md) | Compile the current manuscript in an isolated build directory | Verified PDF and compilation report |

Launch a compatible code agent from the repository root. Invoke a skill by
name, for example: `$audit-results` or "Use audit-results to verify the
reference experiment." An agent that does not auto-discover skills can instead
read the selected SKILL.md and follow it using its terminal. New experiments
require the dependencies and dataset/model access described in the root README.

The workflows protect reference data, distinguish actual recomputation from
cached evidence, and require explicit authorization for publishing changes.
The numerical audit is also directly executable with Python without an agent.

Specification and discovery:
https://developers.openai.com/codex/skills/
