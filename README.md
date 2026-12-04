# Geometric Optimization over Quantum State Spaces: Tight Uncertainty Relations and Resource Certification

[![DOI](https://img.shields.io/badge/DOI-10.1103%2F86gq--fyry-blue)](https://doi.org/10.1103/86gq-fyry)
[![arXiv](https://img.shields.io/badge/arXiv-2602.00595-b31b1b.svg)](https://arxiv.org/abs/2602.00595)
[![Language](https://img.shields.io/badge/Language-PYTHON-orange.svg)](https://www.python.org/)

This repository contains the code accompanying the following article.

**Ma-Cheng Yang and Cong-Feng Qiao**  
[Geometric Optimization over Quantum State Spaces: Tight Uncertainty Relations and Resource Certification](https://doi.org/10.1103/86gq-fyry)  
*Physical Review Letters* **137**, 160201 (2026)  
[Published article](https://doi.org/10.1103/86gq-fyry) · [arXiv:2602.00595](https://arxiv.org/abs/2602.00595)

## 📋 Requirements

The codebase is developed in **Python** and requires packages: numpy, scipy, matplotlib, pypoman, itertools, time, qutip, qbsim.


## 📂 Repository Structure


- **[`entropy_min_outerapproximate`](https://github.com/yangmacheng/Optimal_bound_entropy_UR/blob/master/entropy_min_outerapproximate.py)**
  - **Core Algorithm**: Calculates the minimal entropy of a POVM via Support-Function Based Outer Approximation.

- **[`EUR_two_measurement`](https://github.com/yangmacheng/Optimal_bound_entropy_UR/blob/master/EUR_two_measurement.py)**, **[`EUR_three_measurement`](https://github.com/yangmacheng/Optimal_bound_entropy_UR/blob/master/EUR_three_measurement.py)**
  - Two examples with two and three measurement settings for qutrit.

- **[`vertex_track_povm_entropy`](https://github.com/yangmacheng/Optimal_bound_entropy_UR/blob/master/vertex_track_povm_entropy.py)**
  - Visualization of the convergence of the outer-approximating polytope.

- **[`EUR_steering_detection`](https://github.com/yangmacheng/Optimal_bound_entropy_UR/blob/master/EUR_steering_detection.py)**
  - Quantum steering detection based on entropic uncertainty relations and visualization.

 - **[`W_heatmap_beta_eta`](https://github.com/yangmacheng/Geometric_optimization_quantum_state_spaces/blob/master/W_heatmap_beta_eta.py)**
   - Heatmap for certifiable athermality resource under the restricted measurements.

## Citation

If you use this code in your research, please cite the published article.

```bibtex
@article{Yang2026Geometric,
  author  = {Yang, Ma-Cheng and Qiao, Cong-Feng},
  title   = {{Geometric Optimization over Quantum State Spaces: Tight Uncertainty Relations and Resource Certification}},
  journal = {Physical Review Letters},
  volume  = {137},
  pages   = {160201},
  year    = {2026},
  doi     = {10.1103/86gq-fyry},
  url     = {https://doi.org/10.1103/86gq-fyry}
}
```
