# Drafting the NeurIPS 2026 Workshop Paper

This document outlines the plan for writing the final NeurIPS 2026 workshop paper using the provided LaTeX template (`neurips_2026.tex`), based on our comprehensive `research_log.md` and the verified experimental results.

## User Review Required

> [!IMPORTANT]  
> Please review the proposed paper structure and the narrative focus below. If this aligns with your vision for the workshop, click **Proceed**, and I will generate the complete `.tex` manuscript and accompanying files.

## Open Questions

- **Workshop Track:** The NeurIPS template has several tracks (e.g., `sglblindworkshop`, `dblblindworkshop`). I will default to `dblblindworkshop` (Double-Blind Workshop) unless you specify otherwise.
- **Title:** I propose the title: *"Grokking Dynamical Equations: Extracting Robust Physical Laws via Internal Representation Probing"*. Let me know if you prefer a different title.
- **Authorship:** I will leave placeholder blocks for you to fill in your name and affiliation on Overleaf.

## Proposed Changes (Paper Structure)

I will create a new directory `paper_draft/` in the root of the repository. Inside, I will write the `main.tex` and copy all necessary style files (`neurips_2026.sty`, etc.) and our generated figures.

### Structure & Narrative Mapping

1. **Abstract:** Summary of the problem (brittle symbolic regression), our hypothesis (Neural ODEs grok the dynamics in hidden layers), our method (Linear probe on representations), and key results (56x robustness on Duffing, 60% compute savings with H̃).
2. **Introduction:** 
   - The failure of traditional SINDy under noise.
   - The concept of "grokking" applied to continuous physical systems.
   - Summary of contributions.
3. **Background & Related Work:**
   - Neural ODEs and Symbolic Regression (PySR, SINDy).
   - Mechanistic Interpretability and Grokking.
4. **Methodology:**
   - Architecture: MLP-ODE with Tanh activations.
   - The Probe: Fitting $W_{probe}$ via ridge regression on finite-difference estimates (explicitly stating our honest methodology from the leakage audit).
   - The $H̃$ Stopping Criterion: Unsupervised spectral entropy.
5. **Experiments & Results:** (This will be the core of the paper)
   - *Experiment 1: Noise Robustness (Fig 1)* - Highlighting the 12.7x (Lorenz) and 56.5x (Duffing) improvement over Direct SINDy at 10% noise.
   - *Experiment 2: OOD Extrapolation* - Showing that the probe perfectly extrapolates across phase space while the network output diverges catastrophically.
   - *Experiment 3: Training Dynamics & H̃ (Fig 4)* - Proving that early stopping via $H̃$ saves up to 60% compute (Lorenz at 1% noise).
   - *Experiment 4: Layer Inversion (Fig 3)* - A deep dive into *how* grokking happens (early layers = coordinate chart, deep layers = compressed manifold).
6. **Discussion & Limitations:** 
   - Acknowledging limitations (e.g., SHO linearity, requirement for smooth activations).
   - Future work on causal mechanisms.
7. **Conclusion.**

## Overleaf Setup Instructions

Once the draft is generated and you are happy with the text, the process to move it to Overleaf will be:

1. I will package the `paper_draft/` folder containing `main.tex`, `neurips_2026.sty`, `neurips_2026.bib` (if needed), and all the PDF/PNG files from our `figures/` directory.
2. You will go to **Overleaf.com** $\rightarrow$ **New Project** $\rightarrow$ **Upload Project**.
3. You can either upload a `.zip` of the `paper_draft/` folder (which I can generate for you), or simply drag and drop the `.tex` and `.sty` files and the `figures/` folder into a blank Overleaf project.
4. The document will compile immediately in NeurIPS format.

## Verification Plan

- I will compile the LaTeX code internally to ensure there are no syntax errors, missing brackets, or undefined references before handing it over to you.
- I will verify that the metrics cited in the text perfectly match the `statistical_significance_results.csv` and `control_fd.csv` files to maintain strict scientific integrity.
