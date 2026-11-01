Camera-only copies of the Unitree G1 visual meshes at the 25k level of detail (bodies/unitree_g1/meshes_25k, same names
and licence as those, bodies/unitree_g1/LICENSE), those of 1000 faces or more decimated to 30 % of their faces with quadric error
metrics, or by vertex clustering (1-2 % of the mesh size) where that stalls on open borders (trimesh 5.1.1 + fast-simplification 0.2.0, the tools of renderers/presentation/lod.py; BMX1, 2026-10-30).
Smaller meshes and logo_link.stl are kept (the full 25k mesh is drawn); every mesh is within 1.1 mm of the original. Only the players' head-camera images use them (sport.toml
[observation.camera_lod]); the physics, the collision geometry and the spectators' video use the full meshes.
