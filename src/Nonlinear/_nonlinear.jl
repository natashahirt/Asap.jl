#=
Nonlinear Analysis Module for Asap.jl
=====================================

Provides geometric stiffness, linear buckling and P-delta analysis.

Analysis Types:
- solve_static!     : Linear static (alias for solve!)
- solve_pdelta!     : P-delta iteration with geometric stiffness
- solve_buckling!   : Linear buckling eigenvalue problem

References:
- Cook, Malkus, Plesha "Concepts and Applications of FEA"
- McGuire, Gallagher, Ziemian "Matrix Structural Analysis"
- FinEtoolsFlexStructures.jl by Petr Krysl (MIT License) - geometric stiffness formulations
=#

# Result types
include("types.jl")

# The exact beam-column element (stability functions, proposal 0062)
include("stability_functions.jl")

# Geometric stiffness assembly
include("geometric_stiffness.jl")

# Exact fixed-end forces and in-span field at N (proposal 0062 §2.6, §2.7)
include("member_loads.jl")

# Solvers
include("buckling.jl")
include("pdelta.jl")
