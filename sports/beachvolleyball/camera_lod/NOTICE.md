Camera-only copies of the Unitree G1 visual meshes the sport's world uses (bodies/unitree_g1/meshes, the "standard"
level of detail; same names and licence as those, bodies/unitree_g1/LICENSE), for the players' cameras only (sport.toml
[observation.camera_lod]; the physics, the collision geometry and the spectators' video use the full meshes).

The 27 `.stl` files are made from those standard meshes (2026-11-01): every mesh of 500 faces or more (logo_link.stl
kept) replaced by the candidate with the fewest faces among quadric decimation to 3-60 % of its faces and vertex
clustering (pitch 1-12 % of the mesh's extent) whose two-way deviation is at most 15 mm: every original vertex and face
centre lies within 15 mm of the simplified surface and every simplified vertex within 15 mm of the original one (so a
gap the clustering opens is at most about 3 cm across; the open edges total 6.2 m against 5.3 m for tabletennis_g1's
8 mm set that the sport used before). Tools: trimesh 5.1.1 + fast-simplification 0.2.0 (those of
renderers/presentation/lod.py). The 27 meshes go from 60 004 to 6 701 faces (17 539 in the 8 mm set; a G1 in this
scene 63 k -> 9.5 k faces), max deviation 15 mm. A head camera's pixel (640 x 360, 42.5 degree vertical field of
view) is about 2 mm at 1 m and 4-16 mm at the usual 2-8 m to the other robots: a few pixels at a partner within about
2 m (its head and hands look faceted), about a pixel beyond 4 m.

The 45 `.obj` files (far0.obj, near0.obj, print0.obj, shade_core.obj, footprints.obj, ...) are the players' cameras'
copy of the venue's dressing (scenery.DRESSING: the stands and their crowd, the people and furniture beside the court,
the printed boards, the haze, the floodlights, the baked shadows, the footprints): each the same 1 mm tetrahedron a
metre under the sand, so the players' images show none of it. The spectators' video and the physics keep the full
venue (world.scene_assets gives the dressing to the renderers as OBJ files of these names, the same model). What a
player needs stays: the sand, the court's tapes, the net, the antennae, the posts, the sea, the sky, the windsocks,
the ball, the robots and their shadows. One file per dressing mesh of either scene variant; a new dressing mesh
needs its file (otherwise it is drawn as it is):

    for n in <the scene's dressing .obj asset names>; do printf 'v 0 0 -1\nv 0.001 0 -1\nv 0 0.001 -1\nv 0 0 -0.999\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n' > $n; done

`sand.png` is the players' cameras' sand: one pixel of scene/sand.png's mean colour (223, 206, 162), so the sand and the
court show their colour without the grain (world.scene_assets gives the scene's pictures to the renderers as files of
their names too). On cluster A's Xeon 8592+ a head tile of one llvmpipe thread takes 23.4 ms instead of 27.0 (the grain's
texture sampling); the court's tapes, the net and the posts stay as the cues of where things are.
