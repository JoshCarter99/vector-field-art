# Vector field art studio

A local application for designing hexagonal or square pyramid sculptures. The default artwork is portrait, **35 × 50 inches (889 × 1,270 mm)**. Base shape, width, height and pyramid count are inputs. Artwork dimensions are separate from the Cricut cutting sheet.

## Start on Windows

Clone the repository, then open its folder:

```powershell
git clone https://github.com/JoshCarter99/vector-field-art.git
cd vector-field-art
```

Generated cutting files, previews and catalogue exports are local outputs and are not included in Git. Rebuild the original visual catalogue with `python examples/build_design_catalogue.py` after setting up the environment below. The app's preset menu works immediately from its bundled data.

Double-click **Start Art Studio.bat**. It prepares the locked Python environment and opens the studio at [localhost:8501](http://localhost:8501). Keep its console open while working; press Ctrl+C there to stop the server. Python 3.12 or an installed `uv` is needed for initial setup, along with an internet connection to download dependencies.

If the studio is already running, open the link instead of launching another copy. For a manual start from this folder:

```powershell
.\.tools\bin\uv.exe sync --locked
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost
```

The application runs on your computer. The original notebook remains available as a reference.

## What works in this version

- Editable dimensions in inches or millimetres; regular hexagonal or square bases; derived rows and stable piece IDs. Choose **Base shape** in the sidebar and select **Generate artwork**. The shape is saved with the project; older projects default to hexagons.
- Three field expressions with separate lean and height controls, plus Swirl and the curated eddy-inspired designs in **Field preset**.
- **Diagonal Swell - Riptide**, **Chevron Cascade - Plume**, **Silk Ribbon**, **Iris**, **Royal Fern**, **Pas de Deux**, **Breakers**, **Slipstream** and **Crosscurrent** are fixed 35 × 55 inch artworks. Choose one under **Field preset** and click **Use field preset**. Each has 36 hexagonal rows alternating between 20 and 19 pieces. The saved project stores all 702 tips in `tips_mm` as horizontal offset, vertical offset and height in millimetres, from left to right starting at the bottom. Applying an editable preset unlocks the grid and restores the equation controls.
- **Umbra**, **High Vault**, **Selvedge**, **Rift** and **Firewheel** use the same fixed 35 × 55 inch grid and enable **Allow tips beyond the board**. For a larger backing, centre the unchanged layout on a 39 × 59 inch board. The extra 2 inches on each edge cover the tip overhang of all five designs. The measurements panel lists the extension on each affected side.
- **World in Motion** adds seven north-up, fixed 35 × 55 inch designs. Open **Data behind this design** for the location, sampling date where applicable and source. They use the same 39 × 59 inch backing option. Each relief uses a local scale, so heights cannot be compared between panels as physical measurements.
  - **October Gale**, **Twin Systems**, **Pacific Arc** and **Katrina** use modified Copernicus [ERA5 hourly wind data](https://doi.org/10.24381/cds.adbb2d47) at 10 m, accessed through [Google ARCO](https://github.com/google-research/arco-era5). Higher wind speeds raise the tips. Katrina preserves the original study from 28 August 2005 at 18 UTC, including its six small clearance adjustments. It fits the original 35 × 55 inch board.
  - **Gulf Stream** follows [NOAA CoastWatch geostrophic currents](https://coastwatch.noaa.gov/erddap/griddap/noaacwBLENDEDNRTcurrentsDaily.html) derived from satellite altimetry. Faster water raises the tips. Its [locator map](src/vector_field_art/gulf_stream_map.png) uses [Natural Earth geography](https://www.naturalearthdata.com/downloads/50m-cultural-vectors/). The layout covers roughly 400 × 630 km centred on 38.25°N, 59°W.
  - **Breach** and **Folded Earth** use [Mapzen Terrain Tiles on AWS](https://registry.opendata.aws/terrain-tiles/), including USGS elevation data. Height follows smoothed elevation and the tips lean downhill.
  - Apart from the six adjustments in Katrina, the offsets follow the sampled bearings. Some tips were shortened along those bearings for clearance and edge limits. The weakest flow can produce an upright tip. No network access is needed to load the presets.
- Pyramid and vector views, with perspective, top, front and side cameras and height/lean colouring. Orbit, pan and zoom stay in place when generating artwork, applying a field preset or changing display type or colour. Choosing a different Camera preset deliberately changes the view.
- A single **Artwork colour** picker defaults to Ivory (`#d7d2c5`) and accepts any paper colour. In **Surface → Solid colour**, the pyramids and backing board share that colour. Height/Lean views retain their measurement colours and flagged pieces remain red. Colour persists during the session and does not alter fabrication settings or SVG operation colours.
- Lighting defaults to direction 90°, angle above board 78° and fill light 0.25. Choose a lighting preset or expand **Adjust light angle and contrast** to change those values. Main light strength stays fixed at 1.0. Lighting stays fixed to the board while the camera orbits. It changes face shading; cast shadows between pieces are not simulated.
- Piece selection reuses cached artwork geometry, assembly maps and placement downloads. The main preview updates only the amber selection outline instead of rebuilding the full mesh.
- Height, signed X/Y offsets, complete bounds, overhang, volume, surface area and per-piece CSV measurements.
- Whole-solid 3D intersection tests and conservative clearance checks, with flagged pieces highlighted.
- JSON save/load. Committed settings are immutable; results carry a project hash.
- Single-pyramid nets with a complete base and glue tabs: six side faces and six tabs for hexagons, four side faces and four tabs for squares. Face lengths are preserved and tabs fit their individual receiving faces.
- **Tab sizing** under **Validation and tabs** defaults to **Automatic**: a target depth of 20% of the median base edge, bounded to 6–12 mm or a higher requested minimum. Choose **Manual** to use **Manual target tab depth (mm)**. **Minimum usable tab depth (mm)** defaults to 3 mm; every tab must contain a rectangular glue area this deep and twice as long against its fold (a 3 × 6 mm patch by default), otherwise net generation fails. These are practical design heuristics, not glue-strength certification. Apply changes with **Generate artwork**, then regenerate the sample. The net panel and ZIP guide show the target, actual depths, hinge lengths and glue areas, with a warning for reduced tabs. Settings and sizing results are recorded in project JSON and SVG/ZIP metadata; older projects receive automatic sizing and the 3 mm minimum while retaining their previous target for Manual mode.
- The fan closes on the **shortest apex-to-corner edge**. If it cannot accommodate a usable tab the piece fails validation. The main seam glue patch keeps the configured clearance from other receiving edges. The tip taper and pointed mode’s base corner taper can enter that margin.
- **Validation and tabs → Base closure** defaults to **Jigsaw · diagonal brace + wide final tab** for new hexagonal projects. A full repeated face carries a standard-height brace with 0 mm extra and a reverse-fold glue foot (5 mm automatic target). Fold the four dry supports first, lower the hexagon with its 1 mm inset, glue four side tabs, then fit the wide tab last. The ID and corner arrow go on this final tab. Square projects use pointed or classic tabs. Saved projects keep their base settings.
- **Pointed mounting tabs** are also available. Pointed wraps start at the corners and taper towards a common centre, stopping 1.3 mm short to avoid stacking. Automatic and manual depth targets apply to the side seam in this mode. The ID sits near the hinge, with a small pen cross at the centre. **Folded underside** shows how the wraps land.
- **Base panel inset (mm)** moves only the free edges of the panel inwards, keeping the fold axis and pyramid shape fixed. Start at zero. If the panel bows when dry-fitted, compare a 0.15 mm inset on the same card. Measure the cut panel edge opposite its hinge for calibration.
- In **Validation and tabs → Pyramid tip**, new projects start with **0.00 mm tip tab setback**, **0.75 mm score setback** and **0.30 mm physical tip trim**. All three distances run along the sloping edges from the original point. A saved project keeps its own settings.
  - **Tip tab setback** moves the start of the tapered glue tab away from the point.
  - **Score setback** stops the radial scores short of the point without changing the cut outline. The seam score begins only where the tab is attached. Base scores stay unchanged.
  - **Physical tip trim** removes the point by cutting straight across each face. Zero keeps the point. A positive value leaves a small opening and limits how close the tab and scores can come to the original point. The default 0.30 mm trim and 0.75 mm score setback leave 0.45 mm of unscored card along each radial fold.
- Select **Generate artwork → Cut & fold sample → Generate fold sample → Zoom in on tip** to inspect the cut, tab and actual score starts. Regenerate SVGs and cutting sheets after changing settings. The artwork and collision checks retain the full pyramid. Guided calibration measures trimmed relief to the highest rim point and offsets to the centre of the opening. Test on your stock before cutting a batch.
- **Fold with the scored side outside.** Glue the side seam from the point down. All base tabs extend from the side faces. Where space permits, the tab opposite the hinge is split into three. Fold all gold supports inward without glue (two on the split edge and, on pointed bases with enough room, two more beside the hinge), lower the base onto them and glue the centre tab over its exposed underside. For shorter edges use the single opposite tab first. Wrap the remaining tabs over the underside and press flat. The supports are separate from the glue tabs and each has at least a 2 × 2 mm contact area. Check the result on your own stock before cutting a batch.
- **Draw IDs on sample bases** is on by default in Validation and tabs. This applies to single and guided sample SVGs and their kits. The Cutting sheets panel has its own switch, also on by default. The ID and corner mark avoid the folded exterior tabs. Regenerate previous downloads to get the new geometry and labels.
- Folded tabs are checked against each other on the same receiving face in their final positions, assuming zero sheet thickness. Pointed tabs may touch at shared base vertices. Accepted nets have no tab overlap in that check and the search tries alternative tab placements and sizes when needed. The sample view and SVG/ZIP record the check and its scope. Regenerate older samples to apply it.
- Calibration SVG and ZIP downloads containing a net preview and instructions. Cut outlines and score paths are separate, sized in millimetres and checked against the usable sheet area.
- **Physical calibration** guides you through recording stock and tools, selecting representative samples, cutting/folding, entering actual measurements and reviewing results. It saves exact net/material references, supports unfinished trials, and exports a printable worksheet, JSON log and HTML report. Results are evidence for individual samples, never automatic approval of the whole sculpture.
- **Cutting sheets** checks the complete 3D design, unfolds and verifies every net, then packs the tab-inclusive bounds onto actual cardstock within the mat limits. Preview each sheet and download CUT/SCORE SVGs or a complete ZIP with labeled sheet guides, an assembly overview, piece manifest and validation report. Failed/incomplete checks block sheet exports; pieces are never skipped, shrunk, reflected or split to fit.

The default hexagonal configuration creates **697 pyramids in 34 staggered rows**. Inset rows have one fewer piece than full rows. Square bases align with the board edges and use the same number of pieces in every row; with the default dimensions and 21 columns, this creates **630 pyramids in 30 aligned rows**. Whole bases fit inside the margins, and the layout is centred vertically. Shape, dimensions and count changes regenerate all related geometry and invalidate previous checks and samples.

## Current preset collection

Choose **Diagonal Swell** or **Chevron Cascade** under **Field preset** and click **Use field preset**. Diagonal Swell has straight crests at 30° from vertical. The tips in each trough point down and left along that diagonal. Chevron Cascade has closely spaced, symmetric U-shaped waves of varying widths. Tips point left in the troughs and right at the crests. Heights range from 33–89 mm for Diagonal Swell and 34–89 mm for Chevron Cascade, with maximum sideways tip offsets of 84 mm and 80 mm respectively on the default board. Both keep the current board and spacing. For a square composition, try 50 × 50 inches with 29 pyramids across a full row. Recheck clearance and fabrication after changing the layout.

The menu keeps **Swirl, Orbit, Eddy Garden and Woven Currents**, and adds **Warped Eddies, Confluence, Scattered Vortices, Estuary, Interference and Braided Eddies**. The new designs range from bent repeating cells to uneven interacting whirlpools and meandering flow. All use hexagonal bases by default; you can still choose square bases after applying a design. The doubled lean/height settings remain in effect. New presets are starting designs: run the geometry and fabrication checks before cutting.

Rebuild the curated presets with `.\.venv\Scripts\python.exe examples/build_eddy_presets.py`. The original ten-design catalogue below is retained as an archive; rebuilding it does not replace the current app menu.

## Physics-inspired presets

The **evolving collection** adds eight alternatives while retaining every original: **Interference - Metamorphosis**, **Eddy Garden - Unravelling**, **Migration**, **Fault Lines**, **Tidal Mosaic**, **Double Slit - Wavefronts**, **Crossing Seas - Shoals** and **Resonant Membrane - Trio**. These combine gradual changes in scale, direction and repetition with quieter focal regions. Double Slit - Wavefronts uses squared instantaneous summed amplitude for height and the combined wave slopes for lean; the original Double Slit retains its time-averaged intensity mapping. Shoals is an artistic refraction-inspired variant, not a depth simulation. Regenerate this independent collection with `python examples/build_evolving_presets.py`. The existing doubled lean/height convention still applies. Run fabrication checks for any chosen design before cutting.

Seven additional presets sit alongside the eddy collection: **Double Slit**, **Duck Wake**, **Electric Dipole**, **Twin Currents**, **Quantum Probability**, **Resonant Membrane** and **Crossing Seas**. Open **Physics behind this design** below the preset selector for the model, the height/lean mapping, approximations and a source link. The earlier artistic **Interference** preset remains separate from **Double Slit**.

The fields use dimensionless coordinates stretched to the board. These are static sculptural mappings, not SI-scale simulations. Quantum Probability maps density and its gradient, not particle paths or probability current. Duck Wake is a stylised two-wave wake, not a full Kelvin dispersion calculation. Electric and magnetic cores are softened to avoid singularities. The doubled scales remain: the new designs target roughly 56 mm maximum lean on a dense sample grid and 40–100 mm relief. Existing fabrication checks still need to be run for the chosen board and material.

Rebuild this separate collection with `.\.venv\Scripts\python.exe examples/build_physics_presets.py`; rebuilding the eddy collection preserves it.

## Reference-inspired design collection

Open [the visual design catalogue](exports/design_catalogue/catalogue.html) to compare ten original compositions: Orbit, Eccentric Halo, Spiral Bloom, Ribbon Cycle, Eddy Garden, Tidal Eye, Corner Bloom, Woven Currents, Night Fold and Square Drift. Each includes artwork and vector-field previews, editable equations, suggested colour and loadable project JSON. The [complete catalogue ZIP](exports/design_catalogue.zip) works offline after extraction; open `catalogue.html` with its `projects` and `previews` folders alongside it.

For the current collection, choose a design under **Field preset**, then select **Use field preset**. It applies the saved name, equations, base shape, lean scale and height settings while keeping your committed board dimensions, units, column count, margins, base gap and fabrication settings. Swirl applies its equations and default lean/height while preserving the current name and base shape. App defaults use twice the original X/Y lean and relief height: Swirl starts with a 40 mm horizontal scale and 100 mm height scale; the ten catalogue designs double both height scale and offset as well as horizontal scale. Applying a preset again does not double it again. Saved catalogue JSON files retain their original dimensions and validation records. The archived Square Drift project uses square bases. Paper colour remains your choice in Artwork; lighting starts with the studio defaults. Presets replace the committed field immediately; submit any pending form edits with **Generate artwork** first.

For the exact catalogue layout, use **Open or save a project → Project JSON → Load project** to open a file from `examples/design_library` or the catalogue download. Those complete projects start at 35 × 50 inches, 21 columns and a 2 mm base gap. Set the suggested colour separately, since paper colour is not stored in project JSON; the app starts with its studio lighting defaults.

Every exact starting geometry passed overlap/contact, requested 0.5 mm ideal clearance and board-overhang checks. The catalogue records those results and project hashes in `catalogue.json`. Nets, tabs, sheet packing and physical material trials have not been checked for this collection; run **Cutting sheets** and **Physical calibration** for your chosen design. Geometry edits require fresh checks. The compositions interpret the references rather than recover their source equations; Square Drift uses closed pyramids on a flat board in place of photo 7's apparent open forms.

Rebuild the projects, checks, previews and ZIP with `.\.venv\Scripts\python.exe examples/build_design_catalogue.py`.

## Design workflow

1. Choose the base shape, then enter width, height, columns, margin and base gap in the sidebar. A large board is assembled from separate pieces; it does not need to fit on a cutting mat.
2. Enter Fx, Fy and Fz expressions or apply a preset. Select **Generate artwork** to commit form changes.
3. Inspect the preview and measurements. Run **Check overlaps and clearance** for the current design.
4. Click a pyramid in **Artwork** (or use **Selected piece**) and choose **Inspect selected net** for a side-by-side folded pyramid and cutting net. In **Cut & fold sample**, review the same piece, its tabs and downloads. Set the usable cardstock area inside the mat limits.
5. Open **Physical calibration** for the guided process. Save the stock thickness, tools, adhesive and scored-side setup; prepare a suggested sample and download its guided kit. Follow the import and folding instructions, then enter measurements and observations in **Record trial**. The least-leaning suggestion is not necessarily upright. Test the short, tall and most-leaning examples too, then a small assembled patch.
6. In **Results**, review deviations and incomplete/failed checks. **Continue this saved trial** resumes a result when its exact prepared net and material setup match; **Start another trial** starts with blank observations. Download the calibration log before closing the app; load it next time from **Save or load calibration log**, and load the matching artwork project separately. Save the log even if a trial is incomplete.
7. Open **Cutting sheets**, enter the actual usable stock width/height, margin and spacing, then select **Validate artwork and prepare sheets**. Quarter-turns are optional; turn them off to preserve a fixed stock direction. Progress runs in the background. Cancel stops after the current geometric operation; Resume retains checked nets in the same session. Changing only sheet settings reuses completed net checks. A server restart loses this in-memory work.
8. Review every sheet, then select **Build whole-artwork download** and download the kit. Import only `sheets/mat_…svg` files into Design Space; the labeled `reference/` maps and assembly overview are not cutting files. Assign CUT to Basic Cut, SCORE to Score and optional DRAW to Pen, then Attach all operations for each sheet. Check its listed imported drawing bounds. Enable **Draw IDs and orientation marks on bases** to include green DRAW paths on every concealed base, or label by hand using the sheet guide. Assign DRAW to Pen and Attach it with CUT and SCORE. Pen labels are checked at the requested size including the pen width and 2 mm base-edge clearance; an unreadable or unfitting label blocks labelled exports without rebuilding the nets. The ZIP also includes `nets.json`, `pieces.csv`, `settings.json`, the matching project and validation report, plus any saved calibration log. `labels.json` records the label settings, algorithm and actual paths.

Calibration measurements start blank. The app compares imported drawing width/height (including any export rotation), a cut base edge and assembled relief height with their ideal targets. Signed tip offsets are optional; direction/handedness is a required physical observation. The editable ±0.5 mm starting tolerance is a trial criterion, not a machine accuracy specification. The material profile's mirror checkbox records a manual action in Design Space; exported SVGs remain unmirrored. Changes to material, tabs, design, sheet placement or the net algorithm require a matching new preparation; earlier records remain in history. No dimensions or production settings are automatically compensated from the measurements.

The field uses dimensionless x and y spanning −1 to +1 across the board. A base centre `(cx, cy, 0)` has apex:

```text
(cx + horizontal_scale_mm * Fx,
 cy + horizontal_scale_mm * Fy,
 height_offset_mm + height_scale_mm * Fz)
```

Expressions support `x`, `y`, `aspect` (board width divided by height), `pi`, `e`, numbers, parentheses, `+ - * / **`, and `sin`, `cos`, `tan`, `sqrt`, `exp`, `log`, `abs`, `minimum`, `maximum`. Undefined values and overly complex expressions fail with affected piece IDs. No arbitrary Python is executed. Negative/below-minimum heights are rejected rather than silently modified.

## Assembly map and piece labels

Open **Assembly map** to search by piece ID, highlight its footprint and read its board centre, relief, tip offsets and current cutting-sheet number. Prepare Cutting sheets first to populate sheet numbers. The map is a front view: **R001 is the bottom row**, columns increase left to right, and coordinates start at the board’s bottom-left. Click a centre to select it, hover for its ID and zoom for detail; full ID labels can be toggled for dense artwork. Download the overview SVG and coordinate CSV independently.

The artwork, fold sample and assembly map share one selected piece. Amber edges mark it in the artwork and map; changing the selection preserves the main camera and geometry checks. Choose **Inspect selected net** or **Generate fold sample** to unfold that piece. Selecting another piece hides the previous net and sample downloads until you prepare the new selection. The folded and unfolded panels use true millimetres but fit independently to their panels. Physical calibration trials keep their own prepared samples. Changing geometry invalidates the sample and reconciles the selection with the new design.

Pen labels use two lines (`R001` above `C001`) and a chevron pointing toward physical base corner 0, which is the **upper-right corner in the board’s front view** for both base shapes. The letters’ up direction is unrelated to board orientation. Labels use authored single-stroke paths rather than SVG text or font outlines. The base is concealed after assembly, but the scoring/writing face must be established on a trial; transfer its ID and marked corner to the concealed underside before closing it if needed. Mirroring a complete cutting sheet also mirrors its lettering. Check the ID before folding or transcribe it from the sheet guide. The registration templates always stay front-facing and unmirrored.

For full-size placement guides, set **Template paper width/height**, border and overlap, optionally preview a tile, then **Build assembly template download**. The ZIP contains `assembly_guide.html`, the overview, coordinate CSV, matching project, `registration_manifest.json` and plain-path `registration/tile_…svg` files. Import a registration tile, assign **every path to Pen**, and Attach. These are paper plotting guides with no CUT or SCORE paths. Use a pen no wider than 0.4 mm; verify the listed drawing size and the labelled millimetre scale bar. Do not fit to page or mirror. Default 35 × 50 inch artwork uses 12 tiles (4 across × 3 high) on the default plotting area.

Align matching crosses and repeated outlines in the overlap, trim excess paper where needed and tape the tiles together. The outer line of the double board perimeter is the exact board edge; the second line is 1 mm inside. The page frame is a scale/position reference, not the board edge. Transfer base outlines to the board. Complete piece IDs occur on one tile each; partial outlines repeat at seams. Tile IDs in the page header and piece IDs inside base outlines both use row/column notation. Use their location to distinguish them. Template export fails if a complete readable ID cannot fit or if tile/path limits are exceeded.

These placement guides can be prepared before geometry validation and do not approve a design for fabrication. Changing the artwork, current cutting-sheet settings, label options or template settings hides the corresponding stale downloads. Physical cut/score/draw registration and assembly still require a trial.

## Fabrication status and limits

**Version 0.1 exports include individual calibration samples and whole-artwork cutting plans; neither is automatic production approval.** Folded-tab interference is checked only for ideal final placement on each receiving face. Sheet thickness, folding motion, final glue access and physical assembly still need physical trials. Packing uses conservative bounding rectangles rather than tightly interlocking polygon nets. Replacement-piece exports and material compensation remain future work. Pen IDs and orientation marks are available for cutting sheets, and full-size paper registration templates are available from Assembly map.

Whole-artwork checks run the 3D check with a 120-second budget, then verify source face lengths, face/tab coverage, true hinge paths, usable glue patches, receiver-edge clearance and final tab interference for every net. Final placements are independently checked against sheet margins, requested cut spacing and exact piece coverage. Reports bind to the project, net algorithm, sheet settings and actual placed coordinates; changed inputs hide old downloads. Status never promotes sample calibration to whole-artwork physical approval.

Preparing hundreds of distinct nets currently takes minutes: a small benchmark of five representative pieces estimated about seven minutes for the default 630 square pieces and twenty-three minutes for 697 hexagons on the development machine. These are estimates, not full-batch timings. Progress and cancellation keep the app usable during preparation.

The checker distinguishes overlap, contact, uncertain numerical cases and unconfirmed clearance. Separation is a conservative lower bound, not an exact closest distance. It stops after 100,000 candidate pairs or about 15 seconds and reports **incomplete**, never passed. Extreme lean/dense interactions may reach this limit. Touching bases remain a contact issue even with zero requested clearance; start with a positive base gap.

Layouts are limited to 5,000 pieces. Net search examines 36 fan/base-hinge choices for hexagonal pyramids or 16 for square pyramids; failure means no usable net was found in this family. It never shrinks a piece to fit. Alternative unfolding trees remain on the roadmap.

The default usable area is **292.1 × 596.9 mm** on a Cricut Maker 4 12 × 24 inch mat, with an extra 3 mm sheet margin. Reduce it for smaller cardstock. [Cricut specifications](https://help.cricut.com/hc/en-us/articles/28450495457559-Cricut-Maker-4-Quick-Start-Guide).

In desktop Design Space, import the SVG, assign black CUT to Basic Cut, blue SCORE to Score and green DRAW to Pen when present. **Attach** all layers together. For the single scoring wheel (01) trial, place the finished side up and leave Mirror off. Check drawing dimensions against the ZIP guide. SVG group names alone do not assign operations. Use a test piece to confirm the fold direction and the fit of the base. [Cricut Attach instructions](https://help.cricut.com/hc/en-us/articles/360009380514-How-to-use-Attach-in-Design-Space).

## Command line

After environment setup:

```powershell
.\.venv\Scripts\vector-field-art.exe new --width 35 --height 50 --units inches --output examples/portrait.json
.\.venv\Scripts\vector-field-art.exe inspect examples/portrait.json
.\.venv\Scripts\vector-field-art.exe preview examples/portrait.json --output exports/portrait.html
.\.venv\Scripts\vector-field-art.exe check examples/portrait.json --output exports/validation.json
.\.venv\Scripts\vector-field-art.exe net examples/portrait.json --piece R001-C001 --output exports/sample.zip
.\.venv\Scripts\vector-field-art.exe sheets examples/portrait.json --output exports/cutting-kit.zip
```

For square pyramids, pass `--base-shape square` to `new`, for example:

```powershell
.\.venv\Scripts\vector-field-art.exe new --base-shape square --width 35 --height 50 --units inches --output examples/square-portrait.json
```

`check` returns exit code 1 for incomplete checks, geometry issues or disallowed overhang. Invalid inputs return 2. Reports always distinguish geometry checks from physical material validation.

`sheets` accepts `--sheet-width`, `--sheet-height`, `--sheet-margin`, `--spacing` (all millimetres) and `--no-rotate`. Add `--labels` for pen IDs and corner marks; `--label-height` defaults to 2.5 mm and `--pen-width` to 0.4 mm. It writes a sibling `.validation.json` report and returns 1 without writing a new kit if any check fails. An existing kit at the requested path is left untouched on failure; use the new report and exit code to identify the failed run.

## Development

```powershell
.\.tools\bin\uv.exe sync --locked
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe -m mypy src/vector_field_art
```

Tests cover analytical geometry, random comparisons with an independent intersection oracle, expression limits, true-length nets, SVG scale and handedness, and Streamlit user flows. Physical cut-and-fold acceptance is a separate step. See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full roadmap.

## Hosted Streamlit updates

Deploy `JoshCarter99/vector-field-art`, branch `main`, entrypoint `app.py`.
The entrypoint imports the `src/` directory from the current checkout, so an older
installed package cannot hide source changes pushed to GitHub. Community Cloud
normally updates automatically after a push. If the app remains stale, use
**Manage app → Reboot app**, then refresh the browser. Check the deployment logs
and GitHub repository/branch/entrypoint if it still differs from the repository.
