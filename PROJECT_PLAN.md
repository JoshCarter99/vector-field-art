# Vector field art project plan

Implementation update 4 December 2026 — assembly map and piece labels: added searchable front-view assembly coordinates and cutting-sheet lookup, optional pen-drawn IDs plus source-corner orientation chevrons on concealed bases, and overlapping full-size DRAW-only paper registration tiles. Labels preserve readable size and check ink clearance; template IDs are assigned once while clipped base outlines and shared alignment crosses repeat across overlaps. Templates include physical units, fixed import bounds, scale bars and an assembly guide. These are software-generated guides; Design Space import, drawing/scoring alignment, material and assembly acceptance remain physical trial steps.

Prepared 28 November 2026. This is the implementation roadmap for a local application that turns a mathematical vector field into a buildable paper sculpture.

Implementation update 4 December 2026: whole-artwork software checks, resumable background net preparation, conservative multi-sheet packing and cutting-plan ZIP export are implemented. Each net is checked against its source geometry and tab/hinge constraints; final sheets are independently checked for complete coverage, bounds and spacing. Exports contain CUT/SCORE files, labeled reference sheet guides, a board overview, manifest and validation report tied to exact inputs. Material trials remain separate, and no whole-artwork physical approval is inferred. Machine-drawn IDs and tiled board registration templates are now implemented (see update below). Replacement-piece exports and material compensation remain open within milestone 5. The dated updates below describe earlier states.

Implementation update 3 December 2026: guided physical calibration now records material/tool setup, recommends representative samples, exports exact-reference kits with blank printable worksheets, and stores user-entered measurements and physical checks in a versioned portable log. Status is derived per trial; incomplete trials can be resumed and old results are not applied to changed nets or setups. Actual cutting, folding and measurement still require the user. Small-patch validation, material compensation, full-artwork nesting and production approval remain pending.

Scope update 1 December 2026: the base-shape input now supports squares as well as hexagons throughout the preview, measurements, saved projects, collision checks and single-piece calibration exports. Squares use an aligned grid, four triangular sides, a full square base and four glue tabs. Hexagons retain the original staggered layout. The hexagonal construction described below remains the original design reference; other polygon types and full-artwork production exports remain future work.

Implementation update 30 November 2026: version 0.1 provides the geometry foundation, interactive interface, conservative 3D collision and clearance checks and single-piece calibration nets. Artwork dimensions are editable in inches or millimetres, defaulting to the user's **35 by 50 inch portrait board**. The cutting sheet remains a separate input. Physical calibration, full-artwork nesting and production export are still pending; see README.md for runnable features and current limits.

Build a **Python geometry engine with a Streamlit interface and Plotly previews**, using the existing notebook as a reference. The same calculated geometry must drive the previews, measurements, collision checks and cutting nets. Export **one layered SVG per Cricut mat**, together with an assembly map and a fabrication report. Prove the process with individual pyramids and a small assembled patch before scaling to a full artwork.

## Starting point and scope

`vector_field.ipynb` contains one working code cell using NumPy and Plotly. It samples 21 columns by 30 rows and displays arrows for `F = (-Y, X, sqrt(X*X + Y*Y))`, scaled by `0.06`. Its staggered rows suggest a hexagonal arrangement, but the independent horizontal and vertical spacing does not form a regular triangular lattice. Reuse the vector calculations and arrow rendering approach; replace the layout calculation and extract reusable functions into a package.

The first release will support regular hexagonal bases fixed to a flat rectangular board, one apex per base, arbitrary lean within validated limits, and separate folded cardstock pyramids glued onto the board. The reference images establish the visual direction; their exact construction method is not assumed.

The first release includes saved projects, equation presets, physical dimensions, several previews, numerical measurements, 3D collision and clearance checks, nets with tabs and a closed base, sheet layouts, SVG export and assembly instructions. Later improvements can add more efficient nesting, physically rendered shadows and other base shapes. Direct machine control, structural engineering of the mounting board and automatic simulation of the entire gluing process are outside the first release.

## User workflow

1. Set board width and height in millimetres, edge margin, columns across the board and gap between bases. Derive hexagon size and row count automatically and show the resulting total number of pieces.
2. Choose a preset or enter three expressions for the vector field. Adjust horizontal displacement and height scales independently, with an optional height offset.
3. Inspect arrows, shaded pyramids, a combined view and top/front/side views. Switch colouring between height, lean angle, piece ID and validation status. Inspect one piece through an ID selector and a linked table.
4. Review measurements and problems. Identify affected pieces in the model. Try an explicitly proposed parameter change, then regenerate and revalidate.
5. Select a material profile and inspect a single net, its folds and tabs. Run fabrication validation on the complete project.
6. Pack valid nets onto the actual cardstock size inside the selected mat limits. Review each sheet and export the fabrication package.
7. Import SVGs into Design Space, assign machine operations, verify scale and layout, and cut the calibration sample before the production batch.

Use an explicit Generate/Validate action for expensive work, cache unchanged stages, and invalidate downstream results whenever their inputs change. An edited project must never retain an export-ready status from older geometry.

## Software and libraries

| Area | Decision | Reason and boundary |
| --- | --- | --- |
| Language and environment | Python 3.12 initially; `uv`, `pyproject.toml`, `uv.lock` | Matches the notebook's Python version family. Resolve compatible supported releases at setup and commit the lockfile. Verify installation on Windows. |
| Numerical geometry | NumPy | Arrays, vector evaluation, vertices, normals, distances and measurements. |
| Configuration and persistence | Pydantic plus versioned JSON | Validate units, dimensions and ranges; save editable projects and machine-readable reports. |
| Equation input | Python `ast` parser with a small custom interpreter | Accept only the documented arithmetic grammar and approved numerical functions. No unrestricted `eval`, `exec`, imports or attribute access. |
| Interface | Streamlit | Local browser application with parameter forms, tables, project upload/download and export controls. Keep geometry independent of its rerun model. |
| Visualisation | Plotly `Scatter3d` and `Mesh3d` | Reuse the existing approach; explicitly supply mesh triangles, batch meshes and draw flat faces. |
| Flat geometry | Shapely | Net polygons, tab intersections, outline unions, sheet containment and spatial indexing. It is not the 3D collision engine. |
| Solid geometry | A small NumPy module for convex pyramids | Separating Axis Theorem for intersection; a tested distance routine for clearance. The restricted seven-vertex shape keeps the implementation inspectable. |
| Independent numerical checks | SciPy, initially a development dependency | Use linear programming against face half-spaces as an independent intersection oracle in tests; consider production fallback only if needed. |
| Cutting file generation | Standard-library XML writer and a small SVG exporter | Explicit millimetres, plain path geometry, predictable layers and no dependency on a plotting library's SVG output. |
| Sheet packing | Deterministic rectangle packing first | Pack tab-inclusive bounding rectangles with allowed rotations, then verify actual polygons with Shapely. Optimise irregular nesting later. |
| Quality tools | pytest, Hypothesis, Ruff and a type checker | Analytical fixtures, randomized geometric invariants, export regression checks and maintainable code. |
| Development tools | Git and Codex | Small reviewable changes, durable decisions and reproducible releases. A hosted Git service is optional. |

Streamlit supports Plotly figures, and Plotly can render explicitly indexed triangle meshes. These cover the initial interaction and visualisation requirements. Advanced viewport interactions and cast-shadow rendering should be evaluated separately after the fabrication pipeline works. [Streamlit chart documentation](https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart), [Plotly mesh documentation](https://plotly.com/python/3d-mesh/).

Shapely ignores Z during geometric analysis, so using it alone to approve assembled pyramids would be incorrect. Use it only for planar work and conservative candidate selection. [Shapely manual](https://shapely.readthedocs.io/en/stable/manual.html).

Pydantic provides validation and serialization, while uv records exact resolved dependencies in a cross-platform lockfile. Do not invent exact package pins in this plan; establish and test them during setup. [Pydantic documentation](https://docs.pydantic.dev/latest/), [uv project documentation](https://docs.astral.sh/uv/guides/projects/).

## Geometry and parameter contract

### Physical coordinates and field coordinates

Use millimetres throughout the geometry engine. The board lies in the XY plane, with its lower-left corner at `(0, 0, 0)` and positive Z extending away from the board. In the interface, distinguish **board height** from **maximum pyramid height**.

By default, equation variables `x` and `y` are dimensionless coordinates mapped across the board to `[-1, 1]`. Offer an explicitly labelled physical-coordinate mode later or as an advanced setting; record the coordinate mode in the project. This prevents an innocent change of board size from changing the visual field unexpectedly.

For a base centre `c = (cx, cy, 0)`, evaluate `F = (Fx, Fy, Fz)` and place the apex at:

```text
dx = horizontal_scale_mm * Fx
dy = horizontal_scale_mm * Fy
h  = height_offset_mm + height_scale_mm * Fz
apex = (cx + dx, cy + dy, h)
```

The vector from the base centre to the apex defines the rendered pyramid direction. Bases remain on the board; do not rotate the entire pyramid to orient it. A height offset deliberately changes the input field direction, so show both raw field values and resulting physical offsets. With zero offset and equal scales, this mapping preserves field direction.

Support numeric constants, `x`, `y`, `pi`, `+`, `-`, `*`, `/`, `**`, parentheses and a short function list such as `sin`, `cos`, `sqrt`, `exp` and `abs`. Set limits on expression length, nesting, powers and output magnitude. Reject unknown syntax, division errors, NaN, infinity and negative square roots with the affected piece IDs. The AST parser supplies syntax; the application must enforce the allowed subset. [Python AST documentation](https://docs.python.org/3.12/library/ast.html).

An illustrative starting field in normalized coordinates is:

```text
Fx = -y
Fy = x
Fz = 0.7 + 0.3*cos(pi*x)*cos(pi*y)
horizontal_scale_mm = 20
height_scale_mm = 50
height_offset_mm = 0
```

This is a visual starting point, not a prevalidated fabrication preset. Block zero, negative or below-minimum resulting heights and excessively thin faces. Do not silently take absolute values, normalize vectors, clamp heights or omit invalid cells. Provide explicit transformations if desired and save their settings.

### Hexagonal layout

Start with pointy-top regular hexagons. Define the column count as the number of pieces in a full, unshifted row; inset alternate rows have one fewer piece so all bases remain whole. The first release can require at least two columns. Show actual row count, total count and occupied dimensions before generation.

For usable board width `Wu`, column count `N`, base gap `g`, hexagon circumradius `R` and centre pitch `p`:

```text
R = (Wu - (N - 1)*g) / (sqrt(3)*N)
p = sqrt(3)*R + g
row_spacing = sqrt(3)*p/2
```

Here `g` is the distance between parallel edges of neighbouring bases. Derive rows from usable board height, retaining only full bases, and centre the resulting arrangement vertically. Reject impossible dimensions and radii below the material profile's minimum. Do not stretch hexagons or clip boundary cells to fill the rectangle. Add flat-top orientation only after this contract is stable.

Each pyramid has six base vertices, one apex, six triangular side faces and one planar hexagonal base. Use persistent row/column IDs, consistent vertex winding and explicit face/edge IDs. Triangulate the base only for rendering and numerical processing; its internal diagonals must never become score or cut lines.

### Measurements

| Metric | Definition |
| --- | --- |
| Maximum height | Largest apex Z, with its piece ID. Also report minimum and mean height. |
| X and Y displacement | Signed minimum/maximum `dx` and `dy`, maximum absolute displacement and responsible piece IDs. |
| Complete artwork envelope | Minimum and maximum X/Y/Z across every base vertex and apex; report overall width, depth and height. |
| Board overhang | Amount extending beyond each board edge, separately from base placement. Default to blocking overhang for fabrication; allow it only as an explicit project setting. |
| Direction and length | Maximum lean angle from the board normal, horizontal azimuth per piece, and centre-to-apex length. |
| Geometry validity | Invalid cells, intersecting pairs, contacts, clearance failures and unresolved numerical cases. |
| Fabrication quantities | Pyramid count, total face/base/tab area, cut length, score length, sheet count and material utilisation. |

Describe material utilisation against the usable cardstock area. Derive any cutting-time or assembly-time estimate from measured calibration data; do not present an uncalibrated number as a machine prediction.

## Assembled pyramid validation

Validation must test the complete solid, including strongly leaning tips and interactions with more distant cells.

1. Reject degenerate geometry: invalid heights, zero-area faces, invalid winding or non-finite coordinates. Check a closed surface and the expected analytical volume, `base_area * h / 3`.
2. Build an axis-aligned bounding box around all seven vertices of each pyramid. Expand each box by that piece's material/placement allowance plus half the requested free clearance, then use spatial indexing to find potential interactions. This includes the complete pairwise clearance threshold. Never assume that only the six nearest grid neighbours can collide.
3. Apply the 3D Separating Axis Theorem to each candidate pair: face normals from both pyramids and nondegenerate cross-products of their edge directions. This handles containment as well as crossing faces. [Geometric Tools reference](https://www.geometrictools.com/Documentation/MethodOfSeparatingAxes.pdf).
4. Classify pairs as separated, touching, overlapping or numerically unresolved using documented scale-aware tolerances. Tolerances for numerical error must be separate from physical manufacturing margins. Unresolved cases cannot pass fabrication validation.
5. For separated solids near the clearance threshold, calculate the shortest distance using a tested convex-polyhedron feature-distance routine, covering vertex-to-face and edge-to-edge cases. SAT projection gaps may provide a conservative early pass but must not be reported as the Euclidean distance. Verify the distance routine with analytical cases and an independent numerical method before relying on it.
6. Compare distance with the sum of both pieces' material/placement allowances plus the requested free clearance. These allowances cover stock thickness, folding variation and adhesive. Model tab/glue buildup conservatively or restrict it to the prototype-tested construction. Report ideal collision status separately from material-clearance status.

Use a small positive base gap in the initial fabrication preset; 1 mm is a provisional value to test, not a guaranteed allowance. A zero-gap mode may allow intentional shared base edges at Z=0, but must still reject intersection above the board. Its global minimum distance is zero, so it cannot claim a positive global clearance. Keep it an ideal-geometry preview option until a separate material contact policy is validated.

The interface should highlight offending pairs and show their IDs and locations. It can suggest reducing horizontal scale, increasing base spacing or changing the field. Every suggested change requires a new complete check; do not assume feasibility varies monotonically or automatically alter the artwork during export.

Use a separate half-space formulation with SciPy linear programming to test positive-volume intersection and contact on small fixtures. Allow signed coordinates in the oracle; SciPy's default variable bounds are nonnegative. Avoid implementing the same SAT logic twice and calling that independent verification. [SciPy linear programming reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html).

Passing these checks establishes feasibility within the chosen geometric and material model. Foldability, glue access, tip quality and practical assembly order still need the physical pilot below.

## Nets with tabs and a base

Generate every net from true 3D edge lengths. A top-down projection is not a valid unfolding of an oblique pyramid, and its six side triangles generally have different shapes.

Begin with a connected fan of the six side triangles and a hexagonal base hinged to one base edge. Search alternate fan seams, base attachment edges and traversal directions. Also evaluate a base-centred arrangement with six attached sides. Rank valid candidates by glue accessibility, required seams, minimum tab size and sheet footprint.

If simple layouts fail, explore the face-adjacency spanning trees: each tree specifies which faces stay hinged and which edges become seams. This seven-face pyramid has 320 such hinge trees, so precompute the topology candidates and bound the more expensive tab/layout search. Unfold faces by rigid rotations or equivalent triangle construction. A search timeout or lack of a valid candidate is an explicit failure, not proof that no unfolding exists. A separately cut base can be offered later as a clearly labelled two-part construction; never drop the base silently.

For each candidate:

- Check that all seven faces are present exactly once and that their edge lengths and areas match the 3D source within tolerance.
- Verify that face interiors do not overlap in 2D; shared hinge edges are allowed. Reject sliver faces and unsupported fold geometry.
- Assign exactly one glue tab to each seam pair, with matching edge IDs. Chamfer tab corners and shorten them near the apex and crowded corners. Enforce a minimum useful glue width and area.
- Check tabs against every other face and tab in the flat net. Reject unintended boundary contacts as well as interior overlaps; allow only specified hinges, tab roots and intended common vertices. Enforce material/tool-specific spacing between otherwise separate cut contours. Fold the tabs virtually to check that they lie on the intended receiving face and avoid obvious tab conflicts; physical glue access remains a prototype criterion.
- Record fold direction and an assembly sequence. Close the side shell, then the base where that sequence works; test access for applying pressure to the final seam.
- Emit the outer cut contour and actual internal fold lines separately. At a tab root, emit a fold rather than cutting the tab off. Remove duplicate lines and retain no artificial triangulation edges.
- Put piece IDs, seam marks and orientation marks on tabs or the concealed base where possible. Use a small vector stroke alphabet for plotted labels.

Keep the model's outward-facing surface convention explicit. A preview must show the net, its folded counterpart and the intended scored side. Mirroring belongs to the export/material profile and must be applied consistently to cut, score and draw paths exactly once.

## Cricut export and sheet layout

### Machine constraints

Use layered SVG as the production format. Maker 4 accepts 12 by 24 inch mats, but its ordinary maximum cut area is **11.5 by 23.5 inches**, or **292.1 by 596.9 mm**. Pack inside that area, subtract a configurable extra safety margin, and intersect it with the actual cardstock placement and dimensions. A large mat does not imply equally large cardstock. [Cricut Maker 4 guide](https://help.cricut.com/hc/en-us/articles/28450495457559-Cricut-Maker-4-Quick-Start-Guide).

Design Space accepts SVG and supports grouped vector layers; SVG uploads currently have a 5,000-path limit. Keep each mat file below that limit and use smaller batches where needed. Use the desktop Design Space workflow for the initial release. [Cricut upload instructions](https://help.cricut.com/hc/en-us/articles/360009556313-How-to-upload-images-into-Design-Space).

Use plain paths with physical `width`/`height` in millimetres and a matching `viewBox`. Bake transforms into coordinates and avoid editable SVG text, clipping paths, pattern fills and embedded images. Outline/stroke labels as actual paths and include them in the path budget. [Cricut unsupported SVG items](https://help.cricut.com/hc/en-us/articles/360009553213-Image-uploads-unsupported-items).

Create clearly distinguishable `CUT`, `SCORE` and optional `DRAW` layers. Their names and colours aid selection but do not constitute machine-operation assignments. The user assigns Basic Cut, Score and Pen in Design Space, then **Attaches** all relevant layers for that mat to preserve positions and align operations. Group alone does not preserve the cutting layout. Never use Flatten for the cutting nets. [Design Space operations](https://help.cricut.com/hc/en-us/articles/26751604105879-Canvas-screen-Design-Space-Guide), [Attach instructions](https://help.cricut.com/hc/en-us/articles/360009380514-How-to-use-Attach-in-Design-Space).

Maker scoring wheels require the appropriate QuickSwap housing. Choose the wheel or stylus through the material profile. Double scoring can require working on the back and mirroring asymmetric pieces; the export guide must specify material face, score side and whether mirroring was already applied. [Cricut scoring tool guidance](https://help.cricut.com/hc/en-us/articles/360009518113-Cricut-Scoring-Wheel-Tools).

### Packing and production files

The first packer uses the full tab-inclusive net bounds and conservative spacing between pieces. Allow only configured rotations, respecting paper grain. Never reflect nets as a packing optimisation. Check final polygons, labels, fold paths and cut paths against the permitted sheet region and against other pieces after every transform.

If an individual net does not fit, identify the piece and its required size. Offer a smaller design, another valid unfolding or a later validated multi-part construction. Do not shrink selected pieces or split them over sheets automatically. Prioritise deterministic safe layouts before minimising sheet count; rectangle packing will leave more waste than later polygon nesting.

Export a ZIP containing:

- `project.json`: schema version, field expressions, units, parameters, material profile, generator version and input hash.
- `mat_001.svg`, etc.: production layers for each sheet, with shared placement transforms for all operations.
- `assembly_map.svg`: board coordinates, row/column IDs, cell outlines and orientation. Also supply tiled registration templates when the board exceeds a mat or printer page.
- `pieces.csv`: piece ID, board position, apex, dimensions, net variant and assigned sheet.
- `validation.json`: numerical results, tolerances, configuration hash, errors/warnings and material-profile status.
- `fabrication_guide.html`: sheet previews, expected imported bounds, material orientation, operation assignment, assembly order and calibration instructions.

Keep a calibration coupon separate from production contours so it cannot accidentally become a cut frame around the artwork. Do not draw a mat border on the CUT layer. Check physical size using known path dimensions as well as SVG document units, because import behaviour must be tested in Design Space. Include closed cut outlines, open score lines and single-stroke labels in that import test; a visually correct SVG preview alone is insufficient. Treat Draw plus Cut and Score as the baseline; Print Then Cut is a separate workflow.

Track assembly by stable piece IDs and support exporting replacement pieces without regenerating or renumbering the whole artwork. The board template and pyramid bases must use the same saved coordinates and orientation convention.

## Architecture and repository structure

```mermaid
flowchart LR
    A[Project parameters and equations] --> B[Hex grid and field samples]
    B --> C[Canonical pyramid geometry]
    C --> D[Views and measurements]
    C --> E[Solid collision and clearance checks]
    C --> F[Unfolded faces and tabs]
    F --> G[Net validation]
    E --> H[Fabrication readiness]
    G --> H
    H --> I[Sheet packing and final validation]
    I --> J[SVG files and assembly package]
```

Preview invalid designs for diagnosis, but block production export until required geometry, net and packing checks pass. Distinguish an untested calibration export from a production export with a material profile that has passed physical testing. Store every report against an input hash so previews and exports cannot refer to different designs.

Proposed structure, to be created during implementation:

```text
vector_field.ipynb              existing reference notebook
PROJECT_PLAN.md                this roadmap
pyproject.toml / uv.lock       dependencies and entry points
src/vector_field_art/
    models.py                  project, material and result schemas
    fields.py                  restricted expression evaluator
    grid.py                    hexagon layout and IDs
    geometry.py                vertices, faces and metrics
    collision.py               broad phase, SAT and clearance
    unfolding.py               face layouts and seam matching
    tabs.py                    glue geometry and fold metadata
    packing.py                 mat placements and verification
    svg_export.py              operation layers and path output
    pipeline.py                stage orchestration and invalidation
    cli.py                     repeatable headless generation
    ui/app.py                  Streamlit interface
tests/                         fixtures and meaningful checks
examples/                      versioned project presets
docs/                          decisions and fabrication guide
exports/                       generated, excluded from source control
```

Keep calculation functions independent of UI state, machine-specific SVG conventions and filesystem writes. Use named data models for `Project`, `Pyramid`, `ValidationResult`, `Net`, `MaterialProfile` and `SheetLayout`. Expose the same pipeline through the UI and command line. Start with one package and local files; a database, server deployment and account system are unnecessary for this workflow.

## Implementation milestones

| Milestone | Deliverable | Completion evidence |
| --- | --- | --- |
| 0 — Fabrication contract | Coordinate conventions, schemas, material assumptions and a tiny hand-checkable SVG import sample | Documented Design Space import dimensions, layer behaviour and chosen score-side convention; identify available stock, mat and scoring tool. |
| 1 — Geometry foundation | Extract notebook logic; implement proper hex layout, equation inputs, pyramids, metrics, JSON and CLI | Analytical upright/leaning examples agree with hand calculations; invalid expressions and dimensions fail clearly; saved input reproduces the same geometry. |
| 2 — Single-piece fabrication | One pyramid at a time with a closed base, tabs, fold preview and SVG | Upright, short and strongly leaning examples unfold without overlap, preserve lengths and assemble correctly in the selected stock. |
| 3 — Array validation | Broad phase, SAT, clearance, diagnosis and export gating | Known overlaps, base contacts, distant-tip collisions and containment pass an independent test suite; a small assembled cluster confirms the clearance policy. |
| 4 — Usable design interface | Forms, presets, project save/load, linked views, measurements and net inspection | A user can change an equation, identify an invalid piece, fix it and reproduce the result without editing Python. |
| 5 — Complete fabrication workflow | Multi-sheet packing, SVGs, board templates, manifest and replacement export | Every piece appears once, sheets stay within bounds, the entire exported patch imports and assembles at the intended scale and orientation. |
| 6 — Release hardening | Windows launcher, installation guide, examples, performance work and versioned release | Clean-environment installation works; a larger artwork completes the pipeline; release includes measured timings and a validated material profile. |

Milestone 1 provides an early visual prototype. Milestone 2 is the first physical proof and must happen before extensive interface polish. Milestones 3 and 4 can run in parallel after shared data contracts settle. Milestone 5 depends on validated nets and solids. If physical testing is delayed, continue independent software work while leaving the material profile explicitly unvalidated.

Use milestone completion rather than an assumed AI coding speed to schedule delivery. Re-estimate remaining work after the single-piece trial and the first assembled patch; these expose the largest uncertainties in tab geometry, scoring and practical tolerances.

## Verification and physical acceptance

Automated tests should target failure modes that would waste material or produce an incorrect sculpture:

- Grid: correct regular spacing, full boundary cells, deterministic IDs and derived row counts across small/large boards.
- Fields: constant broadcasting, coordinate mode, domain errors, disallowed syntax, resource limits and zero/negative heights.
- Solids: analytical height, bounds and volume; separated/overlapping/touching cases; near-parallel edges; containment; strongly leaning collisions beyond immediate neighbours.
- Broad phase: compare indexed results with exhaustive all-pairs checks on small random fixtures to prove no candidates are lost.
- Clearance: known point/face and edge/edge minima, symmetry under pair order, invariance under rigid motion and conservative handling at tolerance boundaries.
- Nets: exact face/edge correspondence, preserved lengths/areas, seam partners, no unapproved face/tab overlap and reconstructed closure after folding.
- Sheets and SVGs: exact piece coverage, bounds including tabs, permitted rotations, no duplicate cut/score segments, matching operation transforms, units, path limits and consistent mirroring.
- Pipeline: a parameter change invalidates dependent results; failed or incomplete checks cannot produce a production-ready export; identical inputs reproduce equivalent geometry and layouts.

Benchmark approximately 100, 1,000 and 5,000 pieces on a recorded Windows machine. Initial product targets are a preview within about two seconds for 1,000 pieces and complete validation/packing within about one minute, with progress and cancellation for long jobs. These are targets to measure, not established performance. Batch Plotly traces, cache per-piece geometry and bound unfolding/packing searches before changing the architecture.

The first physical trial uses an upright pyramid, a short pyramid and a strongly leaning asymmetric pyramid. Then assemble a roughly 3 by 3 patch, including varying directions. Check imported scale, cut/score/draw alignment, correct handedness, base flatness, tab access, seam closure, tip quality, clearance, board alignment and assembly order. Record time per piece and any failure photographs or measurements.

Measure stock thickness and record stock name, grain, coating, blade, scoring tool, mat, adhesive and settings. Calibrate minimum face size, tab width, tip setback, clearance and score compensation from these trials. Mat grip and cutting settings depend on the stock; Cricut recommends test cuts. [Cricut cardstock instructions](https://help.cricut.com/hc/en-us/articles/20870548437527-Cricut-Cardstock-Instructions).

Record the tested geometry range in each material profile: base size, height, lean, minimum face angle/altitude and tab dimensions. A profile tested on a small patch does not automatically validate much taller, smaller or more strongly leaning pieces. Flag geometry outside its tested range for a new calibration sample before granting production-ready status.

## AI implementation and project leadership

The lead AI maintains this plan, the task backlog, shared schemas and architecture decisions, and integrates the work. Delegate independent bounded tasks to geometry, fabrication and interface agents once their input/output contracts are fixed. Have an independent reviewer inspect geometry assumptions and export failure cases. Human involvement is concentrated on artistic choices, material selection and operating/measuring the physical prototypes.

For each implementation task:

1. State the expected user-visible result, dependencies and acceptance criteria in a small task brief.
2. Implement a focused change against the shared models; avoid concurrent edits to the same files.
3. Run the relevant analytical/property tests and inspect a representative preview or SVG when the change affects geometry or output.
4. Review assumptions independently, especially for collision, unfolding and scale conversion.
5. Record the result, unresolved limitations and next task. Save decisions and calibration measurements in the repository so future AI sessions retain them.

Preserve the notebook as a reference and add example projects for an upright field, swirl, wave and a deliberately invalid collision case. Keep a small set of reference SVGs and geometries for regression comparison. Code review and physical acceptance should be evidence-based; a plausible screenshot is not proof of a valid net or a collision-free assembly.

The first implementation batch should establish the package and environment, define the project schema, generate a regular hex grid and one oblique pyramid, show its arrows and mesh, and report its dimensions. The next batch should unfold that single pyramid with its base and tabs and produce the calibration SVG. This creates the shortest path from the existing notebook to a tangible result while establishing the foundation for the full application.

## Remaining choices for the physical pilot

Software work can start with the decisions above. Before calibrating the production profile, establish the intended cardstock and its measured thickness, available scoring tool, usable sheet dimensions, desired finish, mounting method and a representative artwork size. Decide whether visible base gaps and board-edge overhang are acceptable artistic choices. These become explicit project/material settings, rather than assumptions hidden inside the geometry code.
