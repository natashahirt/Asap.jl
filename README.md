![](READMEassets/forces-axo.png)

# Asap.jl

Asap is...

- Another Structural Analysis Package
- results As Soon As Possible
- Analysis of Structures Avec Programming
- A Simple Analysis Please

Designed first-and-foremost for information-rich data structures and ease of querying, but always with performance in mind.

## About This Fork

This is an extended fork of the [original Asap.jl](https://github.com/keithjlee/Asap) by Keith Janghyun Lee. It adds significant new capabilities while maintaining API compatibility:

**New in this fork:**

- **Shell elements** - Triangular shell elements with membrane + bending (based on FinEtools)
- **Shell patches** - Stiffened regions within shell meshes (drop panels, column capitals)
- **Composite shells** - Laminated composite materials with ply-level stress recovery
- **Grounded springs** - Elastic foundation/support modeling
- **Modal analysis** - Natural frequencies and mode shapes
- **Second-order analysis** - P-delta, linear buckling (frames + shells)
- **Multi-case solve** - Solve multiple load cases with a single K factorization
- **Mixed models** - Combined frame + shell structures in one model
- **Tributary loads** - Piecewise-linear tributary distribution for frame elements
- **Strip split** - A slab cell's pressure onto its edge beams, one-way or two-way (`strip_split`)
- **Area loads** - Unified surface pressure API for shells
- **Shell queries** - Spatial queries and region integration for design strips
- **Plain SI core** - Every value is a `Float64` in SI units and every geometric input is plain coordinates; a caller holding Unitful quantities converts each at the call site with a named unit (see [Units](#units))

### Installation

Since this is a local fork, add it as a development dependency:

```julia
using Pkg
Pkg.develop(path="path/to/Asap")
```

Or in package mode:

```julia
pkg> dev path/to/Asap
```

---

# Quick Start

Here's a complete example: a 2-story, 2×2 bay building with concrete columns, steel beams, shell floor slabs, foundation springs, and modal analysis.

```julia
using Asap

# =============================================================================
# Materials
# =============================================================================

# Frame sections: keywords, plain SI numbers (m², Pa, m⁴, kg/m³)
concrete = (E = 30e9, G = 12.5e9, ρ = 2400.0)    # name the material once, splat it
concrete_col = Section(; concrete..., A = 0.09, Iz = 6.75e-4, Iy = 6.75e-4, J = 1.0e-3)  # 300×300mm

steel_beam = Section(; A = 7.6e-3, E = 200e9, G = 77e9,   # W310×33
                     Iz = 6.5e-5,    # about local z: bending in the local x–y plane (vertical, U-5)
                     Iy = 1.4e-5,    # about local y
                     J = 2.0e-7, ρ = 7850.0)

# Shell material
slab_material = (E = 30e9, ν = 0.2, ρ = 2400.0)    # name the material once, splat it

# =============================================================================
# Geometry: 2×2 bays, 6m × 6m each, 2 stories @ 3.5m
# =============================================================================

Lx, Ly = 6.0, 6.0    # Bay dimensions, m
H = 3.5              # Story height, m
nx, ny = 3, 3                 # 3×3 grid of columns

# Create column nodes (ground level fixed, upper levels free)
nodes = Node[]
for k in 0:2  # 3 levels: ground, level 1, level 2
    for j in 0:ny-1
        for i in 0:nx-1
            pos = [i*Lx, j*Ly, k*H]
            fixity = k == 0 ? :fixed : :free
            push!(nodes, Node(pos, fixity))
        end
    end
end

# Helper to get node index
node_idx(i, j, k) = k * nx * ny + j * nx + i + 1

# =============================================================================
# Frame Elements: Columns and Beams
# =============================================================================

elements = Element[]

# Columns (vertical)
for k in 0:1  # Between levels
    for j in 0:ny-1
        for i in 0:nx-1
            n_bot = nodes[node_idx(i, j, k)]
            n_top = nodes[node_idx(i, j, k+1)]
            push!(elements, Element(n_bot, n_top, concrete_col; id = :column))
        end
    end
end

# Beams (X-direction)
for k in 1:2  # At each floor level
    for j in 0:ny-1
        for i in 0:nx-2
            n1 = nodes[node_idx(i, j, k)]
            n2 = nodes[node_idx(i+1, j, k)]
            push!(elements, Element(n1, n2, steel_beam; id = :beam_x))
        end
    end
end

# Beams (Y-direction)
for k in 1:2
    for j in 0:ny-2
        for i in 0:nx-1
            n1 = nodes[node_idx(i, j, k)]
            n2 = nodes[node_idx(i, j+1, k)]
            push!(elements, Element(n1, n2, steel_beam; id = :beam_y))
        end
    end
end

# =============================================================================
# Shell Floor Slabs
# =============================================================================

# Define shell section (thickness + material)
slab_section = ShellSection(; t = 0.15, slab_material...)

shell_elements = ShellTri3[]

for k in 1:2  # Each floor level
    for j in 0:ny-2
        for i in 0:nx-2
            # Get bay corners (counter-clockwise)
            corners = (
                nodes[node_idx(i, j, k)],
                nodes[node_idx(i+1, j, k)],
                nodes[node_idx(i+1, j+1, k)],
                nodes[node_idx(i, j+1, k)]
            )
            level_id = k == 1 ? :floor1 : :floor2
            
            # Shell() auto-triangulates any polygon; 1 m triangles keep the model small enough
            # for the dense modal analysis below (the 0.25 m default gives ~30k DOFs)
            append!(shell_elements, Shell(corners, slab_section; target_edge_length = 1.0,
                                          edge_support_type = :pinned, id=level_id))
        end
    end
end

# =============================================================================
# Foundation Springs (at base nodes)
# =============================================================================

springs = Spring[]
k_vertical = 5e7       # Vertical soil spring, N/m
k_horizontal = 1e7     # Horizontal soil spring, N/m

for j in 0:ny-1
    for i in 0:nx-1
        base_node = nodes[node_idx(i, j, 0)]
        push!(springs, Spring(base_node; kx = k_horizontal, ky = k_horizontal, kz = k_vertical))
    end
end

# =============================================================================
# Loads
# =============================================================================

# Floor live load as area load
floor_pressure = 2.5e3   # Pa
loads = AbstractLoad[]

for shell in shell_elements
    push!(loads, AreaLoad([shell], floor_pressure))
end

# =============================================================================
# Model and Analysis
# =============================================================================

# Create unified model (frames + shells; the model adds the shells' interior mesh nodes)
model = Model(nodes, elements, shell_elements, loads)

# Process, add the foundation springs, then factor the stiffness once
process!(model)
add_springs!(model, springs)
f = factor_stiffness(model)

# Static analysis: one column per load case (here the model's own loads)
F = load_matrix(model, f, [model.loads])
U = solve(f, F)                      # displacements on the solve DOFs
X = full_displacements(f, U)         # nDOFs × ncases, m and rad
u = X[:, 1]

# Demands through a recovery map: global Z reaction (N) at node 1
rows = [RecoveryRow(:reaction, 1, 3, 0.0)]
D = demands!(zeros(length(rows), 1), recovery_map(model, f, rows, [model.loads]), f, U)

# Modal analysis
modal_result = modal_analysis(model; n_modes=10)

# Access results
println("\\nFirst 3 natural frequencies: ", round.(natural_frequencies(model; n_modes=3), digits=2), " Hz")
println("Base Z reaction at corner: ", D[1, 1], " N")
```

---

# Units

Asap's structs and results hold plain `Float64` values in SI units (m, N, Pa, kg, s, rad).
Geometric inputs are plain coordinates: points as `NTuple{2,Float64}` or
`NTuple{3,Float64}` in m, triangles as index triples. Unitful is not a dependency of the
core, and `using Asap` alone loads neither it nor Meshes.jl.

- Asap takes no `Unitful` quantities (the Quantity extension was deleted, 0067 D17): a
  caller holding them converts each one to the SI unit at the call site, naming the unit.
Keyword arguments and seed values take plain SI numbers only. Asap defines no units of
its own: US units such as `kip` and `ksi` are not part of Asap. Results are `Float64` in
SI (m, rad, N, N·m).

---

# Core Types

## Nodes

Nodes define spatial positions and boundary conditions.

### `Node` (6 DOF)

For frame and shell models: 3 translations + 3 rotations.

```julia
# Explicit DOFs: [Tx, Ty, Tz, Rx, Ry, Rz]
node = Node([0.0, 0.0, 0.0], [false, false, false, true, true, true])

# Using fixity symbols
node = Node([0.0, 5.0, 0.0], :fixed)   # All DOFs restrained
node = Node([0.0, 5.0, 0.0], :pinned)  # Translations fixed, rotations free
node = Node([0.0, 5.0, 0.0], :free)    # All DOFs free

# With identifier (for filtering)
node = Node([0.0, 5.0, 0.0], :free; id = :floor_node)
```

Available fixity symbols: `:fixed`, `:free`, `:pinned`, `:xfixed`, `:yfixed`, `:zfixed`, `:xfree`, `:yfree`, `:zfree`

## Springs

Grounded springs connect nodes to "ground" with elastic stiffness. Useful for foundation modeling, elastic supports, and isolators.

```julia
# Keywords in SI (N/m, N·m/rad), each defaulting to 0 (free)
spring = Spring(node; kx = 1e6, ky = 1e6, kz = 1e6)

# Per-DOF specification
spring = Spring(node; kx = 1e5, ky = 1e5, kz = 5e5)

# With rotational stiffness
spring = Spring(node; kz = 5e5, krz = 1e6)

# Add springs after processing
process!(model)
add_springs!(model, springs)
f = factor_stiffness(model)   # factor after the springs are in
```

## Sections & Materials

### `Section` (Frame Elements)

Defines cross-section properties for beams and columns.

```julia
section = Section(; A, E, G, Iz, Iy, J, ρ)   # keyword-only, SI; ρ (density) is required
section = Section(; A, E, G, Iz, Iy, J, ρ, Ay, Az)   # Timoshenko: both shear areas

# Example: W310×33 steel beam
w310 = Section(; A = 4.18e-3,   # m²
                 E = 200e9,     # Pa
                 G = 77e9,      # Pa
                 Iz = 6.5e-5,   # m⁴, about local z (bending in local x–y, paired with Ay)
                 Iy = 1.4e-5,   # m⁴, about local y (bending in local x–z, paired with Az)
                 J = 2.0e-7,    # m⁴
                 ρ = 7850.0)    # kg/m³ (required)
```

### Composite Materials

For laminated shells, give `ShellSection` the plies, bottom to top:

```julia
# Plies (SI: m, Pa, kg/m³; θ in rad, 0 or π/2), stacked bottom to top: [0/90/90/0]
ply(θ) = (; t = 0.125e-3, E1 = 181e9, E2 = 10.3e9, G12 = 7.17e9, ν12 = 0.28, θ, ρ = 1600.0)
laminate = ShellSection([ply(0.0), ply(π / 2), ply(π / 2), ply(0.0)])

# Use in a shell
shell = ShellTri3((n1, n2, n3), laminate)
```

## Elements

### `Element` (Frame)

6-DOF frame element for beams and columns.

```julia
element = Element(node_start, node_end, section)
element = Element(node_start, node_end, section; id = :beam_id)

# With end releases (hinges)
element = Element(n1, n2, section; release=:freefree)  # Pin-pin (truss behavior)
element = Element(n1, n2, section; release=:fixedfree) # Fixed-pin
element = Element(n1, n2, section; release=:joist)     # Joist connection
```

Release options: `:fixedfixed` (default), `:fixedfree`, `:freefixed`, `:freefree`, `:joist`,
`:fixedfree_torsion`, `:freefixed_torsion` (one end released in bending as `:fixedfree` /
`:freefixed`, St. Venant torsion GJ/L kept member-wide; the plain one-end releases drop it)

### `ShellTri3`

3-node flat triangular shell element, MITC3+ (flat-facet) of Lee, Lee & Bathe (2014),
*Computers and Structures* 138, 12–23: CST membrane, Reissner–Mindlin bending with the
condensed cubic bubble, and the MITC3+ assumed transverse shear. Curved shells are
faceted; each node has 6 DOF, with a drilling penalty on θz. A triangle that is not
`membrane_only` must share an edge with another such shell or receive rotational
stiffness at two of its nodes: `process!` refuses one that hangs from a single node.

```julia
section = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0)
shell = ShellTri3((n1, n2, n3), section)
```

### `ShellSection`

Combines thickness with material properties. Use this instead of passing thickness and material separately - it's cleaner and lets you bring your own material definitions.

```julia
# Direct specification
section = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 2400.0)

# A second thickness of the same material
section_150mm = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 2400.0)
section_200mm = ShellSection(; t = 0.20, E = 30e9, ν = 0.2, ρ = 2400.0)
```

### `Shell()` - Create Shell Elements

Automatically triangulate any polygon into `ShellTri3` elements. Works with triangles, quads, or any convex/concave polygon.

```julia
section = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 2400.0)

# Default refinement (n=4)
shells = Shell((n1, n2, n3, n4), section; edge_support_type = :pinned)

# Finer mesh for higher accuracy
shells = Shell((n1, n2, n3, n4), 8, section; edge_support_type = :pinned)

# Custom element ID
shells = Shell(corners, section; edge_support_type = :pinned, id=:floor_slab)
```

The model collects the shells' nodes (corners and interior) itself:
```julia
shells = Shell(corners, section; edge_support_type = :pinned)
model = Model(Node[], shells, loads)
```

#### Interior Supports (Continuous Slabs)

A wall or support line under a slab is a constrained line plus supports on the mesh
nodes that land on it. `interior_constrained_lines` makes the line a chain of element
edges with nodes along its length; the caller sets the fixity:

```julia
# 8 m × 4 m slab, wall along x = 4 m
shells = Shell((n1, n2, n3, n4), sec;
    target_edge_length = 0.5,
    interior_constrained_lines = [[(4.0, 0.0), (4.0, 4.0)]],
    edge_support_type = :pinned)
model = Model(Node[], shells, [AreaLoad(shells, 5000.0)])
for nd in model.nodes
    abs(nd.position[1] - 4.0) < 1e-9 && (nd.dof = (false, false, false, nd.dof[4:6]...))   # pinned on the wall
end
process!(model)
f = factor_stiffness(model)
U = solve(f, load_matrix(model, f, [model.loads]))
u = full_displacements(f, U)[:, 1]
```

**Edge support types** (`edge_support_type`, required: no default, register A-268):
| Symbol | Description | Fixed DOFs |
|--------|-------------|------------|
| `:pinned` | Simply-supported | x, y, z translations |
| `:zfixed` | Vertical support only | z translation |
| `:fixed` | Fully clamped | All 6 DOFs |
| `:free` | No constraint | None |
| `Vector{Bool}` | Custom | `[x, y, z, θx, θy, θz]` |

#### Shell Patches (Stiffened Regions)

`ShellPatch` defines a region within a shell mesh that receives a different `ShellSection` — typically thicker. Useful for column drop panels, capital regions, or any locally stiffened zone.

The patch polygon becomes constrained edges in the triangulation, ensuring element boundaries align with the patch boundary. Triangles whose centroids fall inside the polygon receive the patch section.

```julia
# Define a thicker section for the drop panel
drop_section = ShellSection(; t = 0.30, E = 30e9, ν = 0.2, ρ = 2400.0)

# From center + dimensions (rectangular shorthand)
patch = ShellPatch(3.0, 3.0, 1.0, 1.0, drop_section)

# From polygon vertices in m (any simple polygon); the center is its area centroid
patch = ShellPatch([(2.5, 2.5), (3.5, 2.5), (3.5, 3.5), (2.5, 3.5)], drop_section)

# Use with Shell() via interior_patches keyword
shells = Shell(corners, slab_section; edge_support_type = :pinned, interior_patches=[patch])
```

Multiple patches per slab are supported:

```julia
# Drop panels at multiple column locations
patches = [
    ShellPatch(3.0, 3.0, 1.0, 1.0, drop_section),
    ShellPatch(9.0, 3.0, 1.0, 1.0, drop_section),
]
shells = Shell(corners, slab_section; edge_support_type = :pinned, interior_patches=patches)
```

---

## Creating Shells from Custom Meshes

For custom geometry (vaults, domes, imported meshes), build the nodes and the `ShellTri3`
elements directly from point and connectivity data (plain `Float64`, metres):

```julia
points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 1.0, 0.2), (1.5, 1.0, 0.2)]
triangles = [(1, 2, 3), (2, 4, 3)]                       # 1-based vertex indices
section = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 2400.0)

nodes = [Node(collect(p), :free) for p in points]
shells = [ShellTri3((nodes[a], nodes[b], nodes[c]), section) for (a, b, c) in triangles]
```

### Boundary Conditions

A node's `dof` holds six flags `[x, y, z, θx, θy, θz]`, `true` free and `false` fixed. It is
immutable: assign a new one (before `process!`, which numbers the DOFs).

```julia
fix!(n, ks) = (n.dof = ntuple(k -> n.dof[k] && !(k in ks), 6))

for node in nodes
    x, y, z = node.position                                  # m
    abs(y) < 1e-6 && fix!(node, 1:6)                         # clamped edge at y = 0
    abs(x) < 1e-6 && fix!(node, (1, 2, 3))                   # pinned at x = 0
end

model = Model(nodes, shells, [AreaLoad(shells, 5000.0)])
process!(model)
f = factor_stiffness(model)
U = solve(f, load_matrix(model, f, [model.loads]))
u = full_displacements(f, U)[:, 1]
```

| Condition | Fixed DOFs | Code |
|-----------|-----------|------|
| Pinned (translations fixed) | x, y, z | `fix!(node, (1, 2, 3))` |
| Fixed (clamped) | All 6 | `fix!(node, 1:6)` |
| Roller (Z only) | z | `fix!(node, (3,))` |

### Complete Example: Barrel Vault Shell

```julia
using Asap

# Barrel vault (Scordelis-Lo geometry), a quarter by symmetry
R, L = 25.0, 50.0   # radius, length (m)
θ_max = 40 * π/180  # arc angle
n = 8               # mesh density

idx(i, j) = (j - 1) * (n + 1) + i
nodes = [Node([R * sin(i / n * θ_max), j / n * L / 2, R * (cos(i / n * θ_max) - 1)], :free) for j in 0:n for i in 0:n]
section = ShellSection(; t = 0.25, E = 30e9, ν = 0.2, ρ = 2400.0)
shells = ShellTri3[]
for j in 1:n, i in 1:n
    push!(shells, ShellTri3((nodes[idx(i, j)], nodes[idx(i + 1, j)], nodes[idx(i + 1, j + 1)]), section))
    push!(shells, ShellTri3((nodes[idx(i, j)], nodes[idx(i + 1, j + 1)], nodes[idx(i, j + 1)]), section))
end

fix!(n, ks) = (n.dof = ntuple(k -> n.dof[k] && !(k in ks), 6))
tol = R / n / 100
for node in nodes
    x, y = node.position[1], node.position[2]   # m
    abs(y) < tol && fix!(node, (1, 3, 5))                     # rigid diaphragm at y = 0
    abs(y - L / 2) < tol && fix!(node, (2, 4, 6))             # symmetry at y = L/2
    abs(x) < tol && fix!(node, (1, 5, 6))                     # symmetry at the crown (x = 0)
end

model = Model(nodes, shells, [AreaLoad(shells, [0.0, 0.0, -90.0])])   # 90 Pa, downward
process!(model)
f = factor_stiffness(model)
U = solve(f, load_matrix(model, f, [model.loads]))
u = full_displacements(f, U)[:, 1]
```

---

# Loads

Load values are plain numbers in SI (N, N·m, N/m, Pa, m/s²); convert a `Unitful` quantity at the call site with a named unit.

## `NodeForce`

Point force at a node.

```julia
load = NodeForce(node, [0.0, 0.0, -50.0e3])
```

## `NodeMoment`

Point moment at a node.

```julia
load = NodeMoment(node, [0.0, 100.0e3, 0.0])
```

## `LineLoad`

Distributed load along a frame element.

```julia
load = LineLoad(element, [0.0, 0.0, -10.0e3])
```

## `PointLoad`

Concentrated load at a position along an element.

```julia
load = PointLoad(element, 0.5, [0.0, -20.0e3, 0.0])  # At midspan
```

## `AreaLoad`

Surface pressure on shell elements. The unified API for floor/slab loading.

### Scalar + Direction (Traditional)

```julia
# FEM approach: forces at shell nodes (default)
load = AreaLoad(shells, 5000.0)

# Custom load direction (default is -Z gravity)
load = AreaLoad(shells, 5000.0; direction=(0.0, 0.0, -1.0))

# Horizontal wind pressure
load = AreaLoad(shells, 1200.0; direction=(1.0, 0.0, 0.0))
```

### Vector Form (Intuitive)

Specify load as a 3D vector `[px, py, pz]` combining magnitude and direction:

```julia
# 90 Pa downward (gravity)
load = AreaLoad(shells, [0.0, 0.0, -90.0])

# 50 Pa at 45° in XZ plane
load = AreaLoad(shells, [35.36, 0.0, -35.36])

# Horizontal wind + vertical gravity combined
load = AreaLoad(shells, [500.0, 0.0, -2500.0])

# Using N/m² (same as Pa)
load = AreaLoad(shells, [0.0, 0.0, -5000.0])
```

The vector is decomposed internally: magnitude = `norm([px,py,pz])`, direction = normalized vector.

## `TributaryLoad`

Piecewise-linear distributed load from tributary geometry. Defines a load intensity profile along a beam via breakpoint positions and tributary widths, combined with a uniform pressure.

```julia
# Positions in [0, 1] along element, widths at each position
load = TributaryLoad(element, 
    [0.0, 0.25, 0.5, 0.75, 1.0],      # positions (normalized)
    [0.0, 1.5, 2.0, 1.5, 0.0],       # tributary widths (m)
    5000.0                              # pressure (Pa)
)

# Custom direction (default is gravity: (0,0,-1))
load = TributaryLoad(element, positions, widths, pressure, (0.0, 0.0, -1.0))
```

The `pressure` field is **mutable** — update it and re-solve to change load magnitude without rebuilding tributary geometry:

```julia
load.pressure = 7500.0  # Pa (fields are plain SI); update in-place
```

Line load intensity at each breakpoint is `width × pressure` (N/m).

---

# Models

One model type, `Model`, holds a list of frame elements and a list of shell elements;
either may be empty.

```julia
model = Model(nodes, frame_elements, shell_elements, loads)
model = Model(nodes, beams, loads)            # frame elements only
model = Model(nodes, shell_elements, loads)   # shell elements only
```

## Diaphragm Behavior

Shell elements inherently provide **diaphragm action** through their membrane (in-plane) stiffness. When shell elements share nodes with frame elements, they automatically:

- Transfer lateral loads to the frame
- Distribute forces between columns
- Provide in-plane rigidity

**You don't need to add explicit diaphragm constraints**—the shell membrane stiffness handles it naturally through FEA.

```julia
# Concrete slab at floor level (E = 30 GPa, t = 150 mm)
# Provides very stiff diaphragm through membrane action
section = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 2400.0)
floor_shells = Shell((col1, col2, col3, col4), section; edge_support_type = :pinned)

# Share nodes with columns → automatic load transfer
model = Model(all_nodes, columns, floor_shells, lateral_loads)
```

---

# Analysis

## Static Analysis

The linear solve is pure: it never writes results into the nodes or elements. Factor the stiffness once, put each load case in a column, and solve them all together.

```julia
process!(model)
f = factor_stiffness(model)                       # optional kw: geometric_stiffness, exclude_shells
F = load_matrix(model, f, [model.loads])          # basis: a vector of load cases (each a Vector of loads)
U = solve(f, F)                                   # displacements on the solve DOFs, one column per case
X = full_displacements(f, U)                      # nDOFs × ncases, m and rad
u = X[:, 1]

# Demands (reactions, member forces, displacements) through a recovery map
rows = [RecoveryRow(:reaction, 1, 3, 0.0),        # (quantity, target index, k, ξ): node 1, global Z reaction (N)
        RecoveryRow(:Mz, 2, 0, 0.5),              # frame element 2, Mz at midspan (N·m)
        RecoveryRow(:u, 3, 1, 0.0)]               # node 3, global X displacement (m)
D = demands!(zeros(length(rows), 1), recovery_map(model, f, rows, [model.loads]), f, U)
```

Several load cases (pattern loading, combinations, parametric studies) share the one factorization: pass one load vector per case, `load_matrix(model, f, [dead, dead_plus_live, dead_plus_wind])`, and read case `c` from column `c` of `U`, `X` and `D`. After an edit that keeps the topology, refresh with

```julia
update!(model; values_only = true)
refactor!(f, model)    # reuses the symbolic factorization
```

## Modal Analysis

Compute natural frequencies and mode shapes.

```julia
process!(model)
result = modal_analysis(model)              # 6 modes (default)
result = modal_analysis(model; n_modes=10)  # 10 modes

# Access results
result.omegas        # Angular frequencies [rad/s]
result.mode_shapes   # Mode shape matrix (columns = modes)
natural_frequencies(model; n_modes=6)       # the frequencies alone [Hz]

# Mass matrix options
result = modal_analysis(model; n_modes=6, mass_type=MASS_LUMPED)
```

Mass types: `MASS_CONSISTENT` (default), `MASS_LUMPED`, `MASS_CONSISTENT_NO_ROTATION` (Euler–Bernoulli consistent mass; frames only)

## Buckling Analysis

Linear buckling eigenvalue problem: (K + λ·Kg)φ = 0

```julia
result = solve_buckling!(model; n=4)

# Access results
result.load_factors  # Critical load multipliers [λ₁, λ₂, ...]
result.mode_shapes   # Buckling mode shapes
result.bound, result.count  # certificate: `count` load factors lie in (0, bound)
length(result.load_factors)  # number of modes computed
critical_load_factor(model)  # the lowest load factor alone

# Interpretation
# λ > 1.0 → Structure is stable under current loads
# λ < 1.0 → Structure will buckle before reaching full load
# λ = 1.0 → At critical load
```

**Example: Column buckling check**

```julia
# Cantilever column under axial load
nodes = [
    Node([0.0, 0.0, 0.0], :fixed),
    Node([0.0, 0.0, 5.0], :free)
]
column = Element(nodes[1], nodes[2], section)
load = NodeForce(nodes[2], [0.0, 0.0, -500.0e3])

model = Model(nodes, [column], [load])
result = solve_buckling!(model)

if result.load_factors[1] > 1.5
    println("Column OK with safety factor $(result.load_factors[1])")
else
    println("WARNING: Near buckling!")
end
```

## P-Delta Analysis

Second-order effects from gravity loads acting through lateral displacements.

```julia
result = solve_pdelta!(model; max_iter=10, tol=1e-3)

# Access results
result.iterations     # Number of iterations
result.amplification  # max lateral (X, Y) translation, second order / first order (NaN if no sway)
```

`amplification` is a model-wide displacement ratio, not a code amplifier. Code
quantities such as a storey B₂ belong to the design-code layer, with their clause
citations.

**Example: Frame stability check**

```julia
model = Model(nodes, columns ∪ beams, gravity_loads ∪ lateral_loads)
result = solve_pdelta!(model)

if result.amplification > 1.5
    println("WARNING: Significant P-delta effects")
    println("Amplification factor: $(round(result.amplification, digits=2))")
end
```

---

# Post-Processing

Every result is a row of a recovery map: demands `D = R·U + C` at the rows asked for, one
column per load case, on the factor's solve. `RecoveryRow(quantity, target, k, ξ)` names
the row (its docstring has the table): `target` is a position in `model.nodes`,
`model.frame_elements`, `model.shell_elements` or `model.springs`, `ξ` the station along a
frame element (0 to 1).

```julia
f = factor_stiffness(model)
basis = [model.loads]                         # one load case
U = solve(f, load_matrix(model, f, basis))
rows = [RecoveryRow(:Mz, 3, 0, 0.5),          # frame element 3: Mz at midspan (N·m)
        RecoveryRow(:Vy, 3, 0, 0.0),          # its shear at the start node (N)
        RecoveryRow(:deflection, 3, 3, 0.5),  # its global Z deflection at midspan (m)
        RecoveryRow(:Mxx, 12, 0, 0.0),        # shell 12: Mxx at its centroid (N·m/m)
        RecoveryRow(:reaction, 1, 3, 0.0)]    # node 1: Z reaction (N)
rm = recovery_map(model, f, rows, basis)
D = demands!(zeros(length(rows), length(basis)), rm, f, U)
```

Shell rows are centroid resultants in each element's material frame (global X, Y on a
floor with the default keywords); a point or strip value is the caller's weighted sum of
centroid rows (`shell_centroid` gives each triangle's centroid).

---

# Strip Split

`strip_split` splits one slab cell's pressure onto the beams along its edges and returns
a `TributarySplit`: one `TributaryLoad` per beam, in edge order, and the node loads of
any unsupported zone. Polygons are `Vector{NTuple{2,Float64}}` in m; the pressure is in
Pa and acts in −z.

```julia
outline = [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)]
beams = [e1, e2, e3, e4]                      # the FrameElement on each edge (nothing on a :free edge)
types = [:discontinuous, :continuous, :discontinuous, :discontinuous]   # or :free
split = strip_split(outline, beams, [(1.0, 0.0)], types, 4.0e3)            # one way, along x
split = strip_split(outline, beams, [(1.0, 0.0), (0.0, 1.0)], types, 4.0e3) # two way
loads = AbstractLoad[split.loads; split.node_loads]
```

One axis: each strip goes half to each end, or wholly to its root when the other end is
free. Two axes: the share of each axis is fixity-weighted Rankine–Grashof, and each strip
sends its load to its ends by the lever rule. `holes` (keyword) are unbeamed openings.
The docstring gives the rules, the tolerances and every refusal;
`strip_split_tangent` and `pressure_seed` give its derivatives.

---

# Acknowledgments

**Original Author**: [Keith Janghyun Lee](https://github.com/keithjlee) created the original Asap.jl package. This fork extends his excellent work with additional capabilities.

**Shell Formulations**: Based on [FinEtoolsFlexStructures.jl](https://github.com/PetrKryslUCSD/FinEtoolsFlexStructures.jl) by Petr Krysl (MIT License). The shell geometry and transformation code is adapted from his work; `ShellTri3`'s bending and shear are MITC3+ (Lee, Lee & Bathe 2014).

**Shell Buckling**: The shell geometric stiffness implementation follows classical plate theory (Cook et al., Przemieniecki). The [FEniCSx-Shells](https://github.com/FEniCS-Shells/fenicsx-shells) nonlinear Naghdi demo was a helpful reference for understanding shell strain measures.

**Dependencies**: This package builds on [DelaunayTriangulation.jl](https://github.com/DanielVandH/DelaunayTriangulation.jl). [ForwardDiff.jl](https://github.com/JuliaDiff/ForwardDiff.jl) activates `AsapForwardDiffExt`.

---

# Extensions

See also:

- [AsapToolkit](https://github.com/keithjlee/AsapToolkit) - Additional utilities and post-processing
- [AsapOptim](https://github.com/keithjlee/AsapOptim) - Structural optimization
- [AsapHarmonics](https://github.com/keithjlee/AsapHarmonics) - Harmonic analysis
