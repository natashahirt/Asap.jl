"""
    _kw_si(x, ::Val{unit}) -> Float64

A keyword or seed value in SI. Asap's structs hold plain `Float64` values in SI, and a
`Unitful` quantity is converted once at the boundary by the methods in `AsapUnitfulExt`.
Those methods dispatch on a positional argument; keyword arguments do not take part in
dispatch, so a keyword value (and a `ParameterSeed` component) goes through this one
function instead. A plain number is already in SI, in the unit `unit` names, and is
returned as `Float64`; `AsapUnitfulExt` adds the method for a `Quantity`, which converts
it with `ustrip` and throws a `DimensionError` for a quantity of another dimension.

Units (`unit`): `:m`, `:m2`, `:m4`, `:Pa`, `:N`, `:Nm`, `:N_per_m`, `:Nm_per_rad`,
`:m_per_s2`.
"""
_kw_si(x::Real, ::Val) = Float64(x)

"""Standard acceleration of gravity, m/s² (exact by definition, 3rd CGPM 1901)."""
const _STANDARD_GRAVITY = 9.80665
