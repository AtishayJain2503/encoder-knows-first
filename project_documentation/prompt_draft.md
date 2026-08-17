# Teamwork Project Prompt — Draft

> Status: Launched
> Goal: Craft prompt → get user approval → delegate to teamwork_preview

Conduct an aggressive, comprehensive scientific review of the `grokking-equation-discovery` project. Act as a highly critical "Reviewer 2" to identify any remaining empirical gaps, unaddressed edge cases, or missing baselines that could lead to rejection. Design the necessary experimental scripts to close these gaps.

Working directory: c:\Projects\NeurIPS\grokking-equation-discovery\
Integrity mode: development

## Requirements

### R1. Adversarial Review
The team must forensically review all experimental results (CSVs, figures, and methodology). Aggressively scrutinize statistical significance, noise assumptions, OOD methodology, and hyperparameter tuning. Identify the top 2-3 most critical weaknesses.

### R2. Fortification Scripts
For every identified weakness, the team must write Python scripts to run the missing experiments or baselines (without retraining models if possible). **Do NOT execute these scripts**; simply write them so the user can run them locally.

### R3. Synthesis
The team must output a `reviewer_rebuttal_prep.md` document detailing the identified weaknesses, the exact scripts provided to address them, and instructions on how to interpret the results to prove the paper is bulletproof.

## Acceptance Criteria

### Execution & Output
- [ ] An adversarial review is conducted and documented.
- [ ] Python scripts for the new experiments are successfully written and saved to the repository.
- [ ] A final `reviewer_rebuttal_prep.md` document is generated.
- [ ] The team does NOT execute the generated scripts (execution is left to the user).

---
*Next: when approved → delegate via invoke_subagent (see Delegation Protocol)*
