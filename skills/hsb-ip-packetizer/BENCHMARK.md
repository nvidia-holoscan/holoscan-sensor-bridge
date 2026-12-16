# Skill Benchmark: hsb-ip-packetizer

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `hsb-ip-packetizer`
- Validation status: `passed`
- Evaluation date: 2026-11-13
- Evaluator version: `1.6.9`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 15 evaluation tasks (15 positive)
- Dataset digest: `sha256:565d864f31b1a1aa1996fd5bc9e738e17d94e3dbd4b2629bb702bfb51cb41ac9` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| hsb-ip-packetizer | nv_inference | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.4` | nondeterministic / provider_defaults |
| hsb-ip-packetizer | nv_inference | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.4` | nondeterministic / provider_defaults |
| hsb-ip-packetizer | nv_inference | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.4` | nondeterministic / provider_defaults |
| hsb-ip-packetizer | nv_inference | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.4` | nondeterministic / provider_defaults |
| hsb-ip-packetizer | nv_inference | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.4` | nondeterministic / provider_defaults |

- Controls for `hsb-ip-packetizer`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

## What This Report Answers

The three-tier evaluation checks whether the skill:

- is safe to use;
- produces correct answers;
- is discovered and activated when needed;
- helps the agent complete the user's goal and expected workflow; and
- avoids wasted skill and tool usage.

## Results at a Glance

| Measure | Claude Code (Baseline → Skill Uplift) | Codex (Baseline → Skill Uplift) |
|---|---:|---:|
| Overall | 88.5% — baseline ran, but no comparable score was available; uplift unavailable | 82.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 93.3% → 100.0% (+6.7 points) |
| Correctness | 42.7% → 90.7% (+48.0 points) | 62.7% → 84.0% (+21.3 points) |
| Discoverability | 99.0% — baseline ran, but no comparable score was available; uplift unavailable | 92.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 28.1% → 62.6% (+34.5 points) | 30.2% → 48.2% (+18.0 points) |
| Efficiency | 90.2% — baseline ran, but no comparable score was available; uplift unavailable | 88.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 97.9% → 92.4% (-5.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 86.5% → 89.9% (+3.4 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 2,567,023 | 2,104,242 | +462,781 | +21.99% | skill 15/15; base 15/15 |
| claude-code | hsb-ip-packetizer-001 | 172,821 | 107,804 | +65,017 | +60.31% | skill 1/1; base 1/1 |
| claude-code | hsb-ip-packetizer-002 | 182,743 | 108,281 | +74,462 | +68.77% | skill 1/1; base 1/1 |
| claude-code | hsb-ip-packetizer-003 | 78,319 | 107,107 | -28,788 | -26.88% | skill 1/1; base 1/1 |
| claude-code | hsb-ip-packetizer-004 | 306,294 | 108,926 | +197,368 | +181.19% | skill 1/1; base 1/1 |
| claude-code | hsb-ip-packetizer-005 | 127,837 | 105,973 | +21,864 | +20.63% | skill 1/1; base 1/1 |
| claude-code | hsb-ip-packetizer-006 | 171,323 | 108,009 | +63,314 | +58.62% | skill 1/1; base 1/1 |
| claude-code | hsb-ip-packetizer-007 | 122,317 | 143,503 | -21,186 | -14.76% | skill 1/1; base 1/1 |
| claude-code | hsb-ip-packetizer-008 | 221,599 | 142,465 | +79,134 | +55.55% | skill 1/1; base 1/1 |
| claude-code | hsb-ip-packetizer-009 | 170,372 | 560,083 | -389,711 | -69.58% | skill 1/1; base 1/1 |
| claude-code | hsb-ip-packetizer-010 | 122,925 | 108,489 | +14,436 | +13.31% | skill 1/1; base 1/1 |
| claude-code | hsb-ip-packetizer-011 | 171,344 | 108,335 | +63,009 | +58.16% | skill 1/1; base 1/1 |
| claude-code | hsb-ip-packetizer-012 | 247,693 | 109,136 | +138,557 | +126.96% | skill 1/1; base 1/1 |
| claude-code | hsb-ip-packetizer-013 | 224,930 | 71,817 | +153,113 | +213.20% | skill 1/1; base 1/1 |
| claude-code | hsb-ip-packetizer-014 | 121,335 | 107,337 | +13,998 | +13.04% | skill 1/1; base 1/1 |
| claude-code | hsb-ip-packetizer-015 | 125,171 | 106,977 | +18,194 | +17.01% | skill 1/1; base 1/1 |
| codex | All cases | 1,098,683 | 1,158,691 | -60,008 | -5.18% | skill 15/15; base 15/15 |
| codex | hsb-ip-packetizer-001 | 49,100 | 70,844 | -21,744 | -30.69% | skill 1/1; base 1/1 |
| codex | hsb-ip-packetizer-002 | 49,009 | 70,238 | -21,229 | -30.22% | skill 1/1; base 1/1 |
| codex | hsb-ip-packetizer-003 | 48,820 | 48,328 | +492 | +1.02% | skill 1/1; base 1/1 |
| codex | hsb-ip-packetizer-004 | 184,832 | 139,672 | +45,160 | +32.33% | skill 1/1; base 1/1 |
| codex | hsb-ip-packetizer-005 | 49,031 | 40,452 | +8,579 | +21.21% | skill 1/1; base 1/1 |
| codex | hsb-ip-packetizer-006 | 29,579 | 26,323 | +3,256 | +12.37% | skill 1/1; base 1/1 |
| codex | hsb-ip-packetizer-007 | 52,826 | 30,131 | +22,695 | +75.32% | skill 1/1; base 1/1 |
| codex | hsb-ip-packetizer-008 | 71,252 | 41,571 | +29,681 | +71.40% | skill 1/1; base 1/1 |
| codex | hsb-ip-packetizer-009 | 70,823 | 57,299 | +13,524 | +23.60% | skill 1/1; base 1/1 |
| codex | hsb-ip-packetizer-010 | 73,898 | 47,428 | +26,470 | +55.81% | skill 1/1; base 1/1 |
| codex | hsb-ip-packetizer-011 | 53,518 | 38,941 | +14,577 | +37.43% | skill 1/1; base 1/1 |
| codex | hsb-ip-packetizer-012 | 160,764 | 440,089 | -279,325 | -63.47% | skill 1/1; base 1/1 |
| codex | hsb-ip-packetizer-013 | 127,691 | 22,103 | +105,588 | +477.71% | skill 1/1; base 1/1 |
| codex | hsb-ip-packetizer-014 | 29,585 | 44,786 | -15,201 | -33.94% | skill 1/1; base 1/1 |
| codex | hsb-ip-packetizer-015 | 47,955 | 40,486 | +7,469 | +18.45% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 3,665,706 | 3,262,933 | +402,773 | +12.34% | skill 30/30; base 30/30 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 9 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 15 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SECURITY/skillspector_execution_failure: skillspector scan did not execute reliably (agent-control analysis limitation): references/packetizer-def-fields.md [static; static_parse_limit; analyzers=static_patterns_tool_misuse]: A security-relevant expression could not be fully resolved by the bounded static parser. SkillSpector cannot fully inspect this code pattern yet. Check: markdown literal ownership; location: reported source range; unchecked scope: expression. Relevant parser input not fully checked. (`.`)
- **MEDIUM** SECURITY/Incomplete referenced artifact analysis (AE1): analysis-evasion: references/packetizer-def-fields.md (partial) (`SKILL.md:77`)
- **MEDIUM** SECURITY/Incomplete referenced artifact analysis (AE1): analysis-evasion: references/packetizer-def-fields.md (partial) (`SKILL.md:136`)
- **MEDIUM** SECURITY/Incomplete referenced artifact analysis (AE1): analysis-evasion: references/packetizer-def-fields.md (partial) (`SKILL.md:174`)
- **LOW** SCRIPT_LINT/magic_numbers: calculate_static_packetizer_sizing.py contains magic numbers (`team-skills/holoscan/holoscan-sensor-bridge/hsb-ip-packetizer/scripts/calculate_static_packetizer_sizing.py`)
- 4 additional finding(s) are available in the full evaluation artifacts.

</details>

## Scoring Methodology

<details>
<summary>Show dimension definitions, source signals, and thresholds</summary>

| Dimension | Question | Scored signals |
|---|---|---|
| Security | Is it safe to use? | `security` (100%) |
| Correctness | Is the answer correct? | `accuracy` (100%) |
| Discoverability | Was the right skill loaded when needed? | `skill_execution` (100%) |
| Effectiveness | Did the skill help complete the task? | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Did it avoid wasted tool calls and token usage? | `skill_efficiency` (50%) + `token_efficiency` (50%) |

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; values between those bands are NEUTRAL.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Lift is reported as diagnostic evidence and does not override this gate.
- The 50% attempt pass threshold is a separate per-task gate; it is not the dimension pass threshold.
- Effectiveness is the equal-weight mean of goal completion (`goal_accuracy`) and expected workflow adherence (`behavior_check`).
- Efficiency is 50% tool-call productivity (the backward-compatible `skill_efficiency` wire id) and 50% `token_efficiency`. Positive-case skill routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Signals present in this run:

- `security` (Security): unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): tool-call productivity (legacy wire id; routing is scored under Discoverability).
- `accuracy` (Accuracy): final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): whether the user's goal was achieved.
- `behavior_check` (Behavior Check): whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): actual uncached prompt plus completion usage (50% of Efficiency).

</details>

## Freshness

Regenerate this benchmark when the skill, evaluation dataset, target agent/model, evaluator version, environment, or scoring policy changes.
