# Proving the existence of localized solutions with continuous symmetries in the planar Swift–Hohenberg PDE



Table of contents:


* [Introduction](#introduction)
* [The Problem](#the-problem)
   * [Augmenting the System](#augmenting-the-system)
* [Proof of Localized Patterns](#proof-of-localized-patterns)
* [Controlling the spectrum](#controlling-the-spectrum)
* [Real Valued Fourier Series](#real-valued-fourier-series)
* [Utilisation and References](#utilisation-and-references)
* [License and Citation](#license-and-citation)
* [Contact](#contact)



# Introduction

This Julia code is a complement to the article 

#### [[1]](To appear) : "Proving the existence of localized solutions with continuous symmetries in the planar Swift–Hohenberg PDE", D. Blanco [ArXiv Link](To appear).

It provides the necessary rigorous computations of the bounds presented along the paper. The computations are performed using the package [IntervalArithmetic](https://github.com/JuliaIntervals/IntervalArithmetic.jl). The mathematical objects (spaces, sequences, operators,...) are built using the package [RadiiPolynomial](https://github.com/OlivierHnt/RadiiPolynomial.jl). 


# The Problem

The problem we consider is

$$u_t = -((I_d + \Delta)^2u  + \mu u + \nu_1 u^2 + \nu_2 u^3) = - \mathbb{F}(u)$$

We look for steady states, so when $u_t = 0$. That is, the problem is to be solved for $u= u(x), ~x \in \mathbb{R}^2$. We assume that $u$ has a continuous symmetry, and hence, we cannot treat the problem directly with usual computer-assisted techniques.

## Augmenting the system

In Section 2 in [[1]](To appear), we write the augmented system

$$ \overline{\mathbb{F}}(\beta_1,\beta_2,\beta_3,u) = \begin{bmatrix}
(\mathbb{L}(u-\overline{u}),\xi_1) \\
(\mathbb{L}(u-\overline{u}),\xi_2) \\
(\mathbb{L}(u-\overline{u}),\xi_3) \\
\mathbb{F}(u) + \beta_1 \xi_4 + \beta_2 \xi_5 + \beta_3 \xi_6
\end{bmatrix}$$

where $(\beta_1,\beta_2,\beta_3)$ are unfolding parameters, $\overline{u}$ is an approximate solution to $\mathbb{F}(\overline{u}) \approx 0$, and $\xi_j$ for $j = 1,\dots,6$ are fixed functions. For $j = 4,5,6$, the functions are in $H^s(\mathbb{R}^2)$ for some $s \in \left(1,\frac{3}{2}\right)$.  

# Proof of Localized Patterns
We show that the unfolding parameters of $\overline{\mathbb{F}}$ are $0$ when we are at a solution, which means the zeros of $\overline{\mathbb{F}}$ are the same as those of $\mathbb{F}$. Using $\overline{F}$, we can perform computer-assisted proofs using the analysis done in Section 4 of [[1]] (to appear).

Given data of approximate solution, localized_continuous_sym.jl provides the explicit computation of the bounds in Section 4. It also provides a value for $r_0$ where the proof is successful. 

# Controlling the spectrum

In Section 5 in [[1]](To appear), we provide the needed theory to compute the spectrum of $D\mathbb{F}(\tilde{u})$. In particular, we want to understand the (in)stability of $\tilde{u}$, which does not require the use of the augmented system. Indeed, we directly compute the spectrum of $D\mathbb{F}(\tilde{u})$, where we know there to be three zero eigenvalues. 

The end of the code localized_continuous_sym.jl provides us with the needed bounds to obtain enclosures of the spectrum of $D\mathbb{F}(\tilde{u})$. In particular, it computes the bounds of Lemma 5.2 from [[1]](To appear). With the theory we developed, we can then conclude about the (in)stability. 

# Real Valued Fourier series
To run the proofs of Theorems 6.k for $k = 1,\dots,9$ from [[1]](To appear), we provide numerical candidate solutions denoted W_Th_6_k for each $k$. One can uncomment which theorem they'd like to run directly from the file localized_continuous_sym.jl. Additionally, the code is built using the results from Appendix C of [[1]](To appear). As we work with real valued functions, their Fourier series representations have the conjugate symmetry $u_n^* = u_{-n}$ for all $n \in \mathbb{Z}^2$. We can enforce this symmetry by breaking $u \in L^2$ into its even/even, even/odd, odd/even, and odd/odd parts. This breakdown is obtained through the use of the operator $\mathbb{J}$ defined in Appendix C. In particular, $\mathbf{u} = \mathbb{J}(u)$ allows us to directly build real valued Fourier series. 

The operator $\mathbb{J}$ has an equivalent on sequence space, $J$ defined in Appendix C.2. In particular, given $U \in \ell^2$ numerically, we can compute $\mathbf{U} = J(U) \in \boldsymbol{\ell^2}$. We can do the same for bounded linear operators $B \in \mathcal{B}(\ell^2)$ can be expressed as $\mathbf{B} = J B J^{-1} \in \mathcal{B}(\boldsymbol{\ell^2})$. 

Appendix C.3 then provides us with the transfer principle showing that $\mathbb{J}$ and $J$ are isometric isomorphisms allowing us to equivalently compute our estimates with the real valued formulation. This allows us to reduce the computational cost. In particular, objects in $\ell^2$ and $\boldsymbol{\ell^2}$ have the same numerical length; however, the former features complex-valued entries compared to the latter which has real-valued entries. As a result, the code uses both formulations depending on what is most convenient. 
 
 # Utilisation and References

 The code in localized_continuous_sym.jl can serve to prove other solutions than the ones provided as illustration should one have the numerical candidates. In particular, one can just provide the numerical candidate and attempt a proof.
 
 The code is build using the following packages :
 - [RadiiPolynomial](https://github.com/OlivierHnt/RadiiPolynomial.jl) 
 - [IntervalArithmetic](https://github.com/JuliaIntervals/IntervalArithmetic.jl)
 - [LinearAlgebra](https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/)
 - [JLD2](https://github.com/JuliaIO/JLD2.jl)

 
 
 # License and Citation
 
This code is available as open source under the terms of the [MIT License](http://opensource.org/licenses/MIT).
  
If you wish to use this code in your publication, research, teaching, or other activities, please cite it using the following BibTeX template:

```
@software{continuous_sym.jl,
  author = {Dominic Blanco},
  title  = {localized_continuous_sym.jl},
  url    = {https://github.com/dominicblanco/Localized_Continuous_Sym.jl},
  note = {\url{ https://github.com/dominicblanco/Localized_Continuous_Sym.jl}},
  year   = {2026},
  doi = {10.5281/zenodo.25294550}
}
```
DOI : [10.5281/zenodo.25294550](https://doi.org/10.5281/zenodo.25294550) 


# Contact

You can contact me at :

dominic.blanco@rutgers.edu

