#=
A-32: a load whose node, element or shell is not the model's is refused
=======================================================================

Loads are assembled through the DOF indices (`globalID`) of the object they act on. A load
on an object of another model (processed there, so its ids are valid) used to add that
model's DOF indices to this model's load vectors: silently, when both models have the same
numbering (the cases below), or `@inbounds` out of range (a crash) when they do not.
`populate_loads!` now checks every load once (the object at its id is it, `===`) and throws
`ArgumentError` naming the load and the object.
=#

using Test
using Asap

const _A32_SEC = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 6e-5, J = 1e-5, ρ = 7850.0)  # SI
const _A32_SHSEC = ShellSection(; t = 0.01, E = 200e9, ν = 0.3, ρ = 7850.0)                          # SI

"""A 4 m cantilever: nodes, element."""
function _a32_cantilever(id::Symbol)
    n = [Node([0.0, 0.0, 0.0], :fixed; id = Symbol(id, :_base)), Node([4.0, 0.0, 0.0], :free; id = Symbol(id, :_tip))]
    return n, Element(n[1], n[2], _A32_SEC; id = id)
end

"""A 1 m square plate of two triangles, one corner fixed: nodes, shells."""
function _a32_plate(id::Symbol)
    n = [Node([0.0, 0.0, 0.0], :fixed), Node([1.0, 0.0, 0.0], :pinned),
         Node([1.0, 1.0, 0.0], :pinned), Node([0.0, 1.0, 0.0], :pinned)]
    return n, ShellTri3[ShellTri3((n[1], n[2], n[3]), _A32_SHSEC; id = id),
                        ShellTri3((n[1], n[3], n[4]), _A32_SHSEC; id = id)]
end

_a32_msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : "not an ArgumentError: $e" end

@testset "A-32: loads on objects of another model" begin
    @testset "member load on another model's element" begin
        nB, eB = _a32_cantilever(:b)
        mB = Model(nB, Element[eB], Asap.AbstractLoad[NodeForce(nB[2], [0.0, 0.0, -1.0e3])])
        process!(mB)                                     # eB has valid ids: B's numbering = A's
        nA, eA = _a32_cantilever(:a)
        mA = Model(nA, Element[eA], Asap.AbstractLoad[NodeForce(nA[2], [0.0, 0.0, -1.0e3]),
                                                       LineLoad(eB, [0.0, 0.0, -5.0e3]; id = :stray)])
        msg = _a32_msg(() -> process!(mA))
        @test occursin("populate_loads!: load 2, LineLoad :stray", msg)
        @test occursin("element (id :b) is not a frame element of this model", msg)
    end

    @testset "nodal load on another model's node" begin
        nB, eB = _a32_cantilever(:b)
        process!(Model(nB, Element[eB], Asap.AbstractLoad[NodeForce(nB[2], [0.0, 0.0, -1.0e3])]))
        nA, eA = _a32_cantilever(:a)
        mA = Model(nA, Element[eA], Asap.AbstractLoad[NodeMoment(nB[2], [0.0, 1.0e3, 0.0]; id = :strayM)])
        msg = _a32_msg(() -> process!(mA))
        @test occursin("populate_loads!: load 1, NodeMoment :strayM: its node is not a node of this model", msg)
    end

    @testset "area load on another model's shells" begin
        nB, sB = _a32_plate(:b)
        process!(Model(nB, sB, Asap.AbstractLoad[AreaLoad(sB, 1.0e3)]))
        nA, sA = _a32_plate(:a)
        mA = Model(nA, sA, Asap.AbstractLoad[AreaLoad(sA, 1.0e3),
                                             AreaLoad(ShellTri3[sA[1], sB[2]], 1.0e3; id = :strayA)])   # mixed: the 2nd is foreign
        msg = _a32_msg(() -> process!(mA))
        @test occursin("populate_loads!: load 2, AreaLoad :strayA: shell (id :b) is not a shell element of this model", msg)
    end

    @testset "the model's own loads pass" begin
        nA, eA = _a32_cantilever(:a)
        mA = Model(nA, Element[eA], Asap.AbstractLoad[LineLoad(eA, [0.0, 0.0, -5.0e3]),
                                                       NodeForce(nA[2], [1.0e3, 0.0, 0.0])])
        process!(mA)
        @test abs(mA._Pf[eA.globalID[3]]) ≈ 5.0e3 * 4.0 / 2      # wL/2 at the base, N
        update!(mA; loads_only = true)                       # update! runs the check too
        @test mA._P[nA[2].globalID[1]] == 1.0e3
    end
end
