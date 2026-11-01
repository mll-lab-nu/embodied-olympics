`camera_lod/`: camera-only copies of the 35 Unitree G1 visual meshes the match draws (bodies/unitree_g1/meshes, same
names and licence as those: bodies/unitree_g1/LICENSE), each decimated to 20 % of its faces (at least 64) with quadric
error metrics (trimesh 5.1.1 + fast-simplification 0.2.0, the tools of renderers/presentation/lod.py; 62 823 faces in,
25 411 out: pelvis_contour_link.stl stays near full, 8 906 to 8 744, and logo_link.stl is not decimated).
`camera_lod.json` lists each file's faces (in, out) and sha256. Only the players' head-camera and broadcast images use
them (sport.toml [observation.camera_lod]; scene.scene_assets gives the renderer the meshes by name); the physics, the
collision geometry and the spectators' video use the full meshes.
