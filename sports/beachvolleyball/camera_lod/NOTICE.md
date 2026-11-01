Camera-only copies of the Unitree G1 visual meshes the sport's world uses (bodies/unitree_g1/meshes, the "standard"
level of detail; same names and licence as those, bodies/unitree_g1/LICENSE), for the players' cameras only (sport.toml
[observation.camera_lod]; the physics, the collision geometry and the spectators' video use the full meshes).

The files are byte copies of tabletennis_g1's camera_lod (release/tabletennis_g1-v0.1 f4b68f18d, 2026-10-31), made
from the same standard meshes: every mesh of 500 faces or more (logo_link.stl kept) replaced by the simplification
with the fewest faces among quadric decimation to 15-60 % of its faces and vertex clustering (pitch 1-4 % of the
mesh's extent) whose every original vertex lies within 8 mm of the simplified surface (trimesh 5.1.1 +
fast-simplification 0.2.0, the tools of renderers/presentation/lod.py). The 27 meshes go from 60 004 to 17 539 faces
(a G1 in this scene: 63 k -> 20 k faces), max deviation 8.0 mm. Here a head camera's pixel (640 x 360, 42.5 degree
vertical field of view) is about 2 mm at 1 m and 4-16 mm at the usual 2-8 m to the other robots: a few pixels at a
partner's silhouette within about 1 m, about a pixel beyond 4 m.
