"""
    taylor_hood_spaces(model, udiri; order = 2)

Continuous vector Q`order` velocity and continuous P`order-1` pressure.
The whole boundary tag `"boundary"` is Dirichlet, with value `udiri(x)`.
Pressure has a zero mean, which removes the Stokes null space when every
velocity component is prescribed.
"""
function taylor_hood_spaces(model, udiri; order::Integer = 2)
    D = num_cell_dims(model)
    reffe_u = ReferenceFE(lagrangian, VectorValue{D, Float64}, order)
    reffe_p = ReferenceFE(lagrangian, Float64, order - 1)
    V = TestFESpace(model, reffe_u; conformity = :H1, dirichlet_tags = "boundary")
    Q = TestFESpace(model, reffe_p; conformity = :H1, constraint = :zeromean)
    U = TrialFESpace(V, udiri)
    P = TrialFESpace(Q)
    return MultiFieldFESpace([U, P]), MultiFieldFESpace([V, Q])
end
