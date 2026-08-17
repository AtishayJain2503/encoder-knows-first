"""
Root Entrypoint Wrapper for make_figures_neurips.py.
Delegates to scripts/make_figures_neurips.py for NeurIPS publication figure generation.
"""

import sys
import os
from pathlib import Path

# Add scripts directory to sys.path
scripts_dir = Path(__file__).resolve().parent / "scripts"
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

from make_figures_neurips import (
    main,
    set_neurips_style,
    setup_publication_style,
    find_repo_root,
    resolve_path,
    ensure_output_directory,
    parse_noise_robustness,
    plot_noise_robustness,
    parse_cross_system,
    parse_cross_system_generalization,
    plot_cross_system,
    plot_cross_system_generalization,
    parse_layer_ablation,
    plot_layer_ablation,
    parse_grokking_dynamics,
    plot_grokking_dynamics,
    export_figure,
    build_cli_parser,
)

if __name__ == "__main__":
    sys.exit(main())
