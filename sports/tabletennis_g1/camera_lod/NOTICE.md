Camera-only copies of the Unitree G1 visual meshes the sport's world uses (bodies/unitree_g1/meshes, the "standard"
level of detail; same names and licence as those, bodies/unitree_g1/LICENSE), for the players' cameras only (sport.toml
[observation.camera_lod]; the physics, the collision geometry and the spectators' video use the full meshes).

Every mesh of 500 faces or more (logo_link.stl kept) is replaced by the simplification with the fewest faces among
quadric decimation to 15-60 % of its faces and vertex clustering (pitch 1-4 % of the mesh's extent) whose every original
vertex lies within 8 mm of the simplified surface (trimesh 5.1.1 + fast-simplification 0.2.0, the tools of
renderers/presentation/lod.py; g1tt release, 2026-10-31). The 27 meshes go from 60 004 to 17 539 faces (a G1 in the
view model: about 20 k faces), max deviation 8.0 mm: at the cameras' distances (about 1.5-5 m; 480 x 360 tiles, 45 degree vertical
field of view: a pixel is 3.5-12 mm) about a pixel at the robots' silhouettes.
