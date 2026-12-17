# Chapter 3 - Statistical Uncertainty Quantification of Random Field Parameters

Companion code for the book *Probabilistic Geotechnical Site Characterisation Using Limited Data* by Xiao-Hui Qi.

This repository contains the Python code for Chapter 3 of the book. The chapter compares the moment method and maximum likelihood with the Whittle-Matern autocorrelation function, computes confidence intervals and regions with the Wald test and the likelihood ratio test, and turns the likelihood ratio test into a prior distribution for Bayesian updating.

## Installation

1. Install Anaconda (Python 3.8 or later). It includes numpy, scipy, pandas and matplotlib.
2. Open the Anaconda Prompt, change to this folder and run the following command.

```
pip install -e .
```

## Running the scripts

```
cd chapters/ch03
python fig3_x_wm_acf.py                                 # Figure 3.1, Whittle-Matern ACF
python tabA1_coverage.py                                # Table 3.3, coverage of the confidence regions (simulation)
python georisk_prior.py                                 # Section 3.4, LRT-based prior
python georisk_mcmc.py                                  # Section 3.5, Bayesian updating
python tab3_1_james_bay.py "James Bay Field Vane data.xlsx" # Tables 3.8 and 3.9 (needs the James Bay data)
python tab3_2_keswick.py Horiz2_.txt                    # Tables 3.1 and 3.2 (needs the Keswick data)
```

Results are written to `chapters/ch03/output/`. Scripts with the option `--jobs` run on several processor cores. On Windows, run them from the Anaconda Prompt, not from an interactive window. All random simulations use fixed seeds, so every run reproduces the numbers of the book.

## Data

The simulated random fields of Sections 3.3.3, 3.4 and 3.5 are included in `chapters/ch03/output/` (`rf500_appendix.npz`, `rf500_georisk.npz`). The James Bay vane shear data (DeGroot and Baecher 1993) and the Keswick horizontal CPT data (Jaksa et al. 1994) are not distributed. Please request them from the original authors. The scripts take the file path as an argument. The South Parklands CPT data are available under the CC BY 4.0 licence at https://doi.org/10.4225/55/59ba10ee71ad7.

## Package

The folder `pysitechar/` contains the complete companion package. It is the same in the repositories of all chapters, so functions from other chapters are also available.

## Source

The chapter is based on the following paper.

Qi, X. (2023). Estimation of random field parameters for soil properties. A Bayesian method with a new prior distribution. In *Geo-Risk 2023*, Geotechnical Special Publication 345, ASCE, 59-68.

## Licence

The code is released under the MIT licence (see `LICENSE`).
