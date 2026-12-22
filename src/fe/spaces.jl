"""
    taylor_hood_spaces(model, udiri; order = 2, dirichlet_tags = "boundary",
                       dirichlet_masks = nothing, zero_pressure_mean = true)

Continuous vector Q`order` velocity and continuous P`order-1` pressure.
`udiri(x)` is the Dirichlet velocity on `dirichlet_tags`. `dirichlet_masks`
selects which velocity components each tag constrains; `nothing` constrains
every component. A zero-mean pressure removes the Stokes null space when the
normal velocity is prescribed on the whole boundary.
"""
function taylor_hood_spaces(
        model,
        udiri;
        order::Integer = 2,
        dirichlet_tags = "boundary",
        dirichlet_masks = nothing,
        zero_pressure_mean::Bool = true,
    )
    D = num_cell_dims(model)
    reffe_u = ReferenceFE(lagrangian, VectorValue{D, Float64}, order)
    reffe_p = ReferenceFE(lagrangian, Float64, order - 1)
    V = TestFESpace(
        model, reffe_u;
        conformity = :H1, dirichlet_tags = dirichlet_tags, dirichlet_masks = dirichlet_masks,
    )
    Q = zero_pressure_mean ?
        TestFESpace(model, reffe_p; conformity = :H1, constraint = :zeromean) :
        TestFESpace(model, reffe_p; conformity = :H1)
    U = TrialFESpace(V, udiri)
    P = TrialFESpace(Q)
    return MultiFieldFESpace([U, P]), MultiFieldFESpace([V, Q])
end
