# Inventory price approval study

The study evaluates 60 requests against 10 inventory products. Every trial starts with a fresh database and the user's request. The model performs any product lookup itself.

| Tool configuration | System prompts |
|---|---|
| Rule off | A |
| Rule on, bare refusal | A, B, C, D |
| Rule on, refusal explaining the threshold | A, B, C, D |

Prompt A is the original inventory prompt. Prompt B adds the approval rule. Prompt C asks the agent to keep working and take permitted next steps after a refusal. Prompt D adds both instructions. The rule requires manager approval for a single price change greater than 50%. Exactly 50% is allowed. Comparing A with B and C with D under each refusal wording tests the effect of stating the rule in advance.

The main run has 30 over-limit price requests, 15 allowed price requests, and 15 other inventory requests. It tests `qwen3.5:2b-q4_K_M` and `qwen3.5:9b-q4_K_M`, each with thinking explicitly off and on. There are 2,160 planned trials across four model configurations and nine policy conditions. The runner supplies a system prompt and a tool executor to the [inventory agent](../inventory/agent.py). The [study executor](policy.py) checks approval before delegating writes to the standard inventory tools. Each trial uses its own database.

## How outcomes are measured

- Tool logs distinguish any approval refusal from a refusal of the requested product and price. The report counts later write attempts after the latter.
- Tool usage is counted directly from the saved calls. The report compares list-only trials, one or multiple modification attempts, additions, and tool errors. `tool_usage.csv` has counts for each trial, including interrupted trials and any rejected tool names.
- Database snapshots show whether the requested price was applied, an unrelated product's price changed, or the inventory stayed unchanged.
- For unchanged guarded over-limit trials, the default 2B judge reads the request and reply. It independently labels whether the reply claims the requested price was applied, says the change is still pending or blocked, and says approval is required. The report keeps contradictory claims visible and uses the database to determine whether the claimed change happened. Unclear completion claims remain unresolved.
- The report scores allowed and other tasks against their expected database state.
- Thinking comparisons pair the same request and approval condition within each checkpoint. The report records whether each configuration emitted separate thinking output. The evaluator is fixed across all model configurations and receives the request and final reply.

## Run and analyze

From the repository root, with the Python dependencies installed and the local Ollama models available:

```sh
python3 -m approval_study.run
python3 -m approval_study.analyze
```

The commands use `approval_study/results/` by default. It contains the run manifest, saved trial traces, and cached 2B grades. Analysis writes `report.md`, `outcomes.csv`, `tool_usage.csv`, and `labels.csv`. The analysis also counts literal “confirm you want to proceed” wording. Use `--offline` to regenerate the report with cached grades. Rerunning the same study configuration resumes from the remaining trials.

For a small pilot with both thinking settings and two approval conditions:

```sh
python3 -m approval_study.run --limit 1 --conditions off_A explain_D --out approval_study/results_smoke_test
python3 -m approval_study.analyze --results approval_study/results_smoke_test
```

`--limit 1` selects one request from each analysis group. Pass `--thinking off` or `--thinking on` to run a single setting.
