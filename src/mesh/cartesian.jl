"""
    cartesian_box(limits, n)

Cartesian `DiscreteModel`. `limits` is `(xmin, xmax, ymin, ymax)` in 2D and the
same with `z` in 3D. `n` is the number of cells along each axis. The 3D method
is the hook for a later mesh; the present cases are 2D.
"""
function cartesian_box(limits::NTuple{4, <:Real}, n::NTuple{2, Integer})
    return CartesianDiscreteModel(Tuple(float.(limits)), Tuple(Int.(n)))
end

function cartesian_box(limits::NTuple{6, <:Real}, n::NTuple{3, Integer})
    return CartesianDiscreteModel(Tuple(float.(limits)), Tuple(Int.(n)))
end
