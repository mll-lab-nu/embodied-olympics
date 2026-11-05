`camera_lod/`: camera-only copies of the 35 Unitree G1 visual meshes the match draws (bodies/unitree_g1/meshes, same
names and licence as those: bodies/unitree_g1/LICENSE), each decimated to 20 % of its faces (at least 64) with quadric
error metrics (trimesh 5.1.1 + fast-simplification 0.2.0, the tools of renderers/presentation/lod.py). Four meshes the
quadric step cannot bring under twice that (finely tessellated fillets: pelvis_contour_link, torso_link_rev_1_0,
left_knee_link, right_knee_link) first have their vertices merged within 1 mm (vertex clustering: each cell's vertices
replaced by their mean, degenerate and repeated faces dropped; the shape kept to about 1 mm), then the quadric step
again. logo_link.stl is not decimated. 62 823 faces in, 14 589 out.
`camera_lod.json` lists each file's faces (in, out) and sha256. Only the players' head-camera and broadcast images use
them (sport.toml [observation.camera_lod]; scene.scene_assets gives the renderer the meshes by name); the physics, the
collision geometry and the spectators' video use the full meshes.

`camera_lod_cluster/`: the same 35 meshes (same names and licence) by vertex clustering in a 4 cm grid
(screen/lod_cluster.py: each vertex moved to its cell's mean, degenerate and repeated faces dropped; the shape within
about one cell of the original's, no spikes on the thin shells), 62 823 faces in, 3 135 out; `camera_lod_cluster.json`
lists each file's faces and sha256. For the players' images only, when sport.toml [observation.camera_lod] names it
(the drawing-only simplification, scene.players_xml); no task uses it unless it does.
