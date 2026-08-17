# Learning Proposal: Symmetrical Baselines in ML Experiments

## Classification
**New Rule** (Scientific Methodology Guardrail)

## Rationale
During the Out-of-Distribution (OOD) generalization experiment, I initially compared the integration of the Probe's extracted SINDy equation against the Neural ODE's raw forward-pass. You correctly pointed out this was an "apples-to-oranges" comparison that artificially inflated the probe's advantage, because symbolic equations inherently extrapolate better than neural networks. The fair comparison was `SINDy(Probe)` vs `SINDy(Output)`. 

This is a profound methodological insight. When evaluating representation quality, we must perfectly isolate the variable being tested by keeping the evaluation mechanism (e.g., symbolic integration) perfectly symmetrical.

## Proposed Addition to Rules
I propose adding the following rule to ensure we never make this methodological error again in future research projects:

> **Fairness in Experimental Baselines:** When comparing the performance of different internal representations or models (e.g., a hidden probe vs. the final output), ensure the downstream evaluation mechanism is perfectly symmetrical. Do not mix evaluation modalities (e.g., comparing a symbolic equation's analytic integration against a neural network's raw forward pass). Always isolate the specific variable being tested to prevent confounding factors from artificially inflating the results.
