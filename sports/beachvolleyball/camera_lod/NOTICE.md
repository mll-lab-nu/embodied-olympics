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

The 45 `.obj` files (far0.obj, near0.obj, print0.obj, shade_core.obj, footprints.obj, ...) are the players' cameras'
copy of the venue's dressing (scenery.DRESSING: the stands and their crowd, the people and furniture beside the court,
the printed boards, the haze, the floodlights, the baked shadows, the footprints): each the same 1 mm tetrahedron a
metre under the sand, so the players' images show none of it. The spectators' video and the physics keep the full
venue (world.scene_assets gives the dressing to the renderers as OBJ files of these names, the same model). What a
player needs stays: the sand, the court's tapes, the net, the antennae, the posts, the sea, the sky, the windsocks,
the ball, the robots and their shadows. One file per dressing mesh of either scene variant; a new dressing mesh
needs its file (otherwise it is drawn as it is):

    for n in <the scene's dressing .obj asset names>; do printf 'v 0 0 -1\nv 0.001 0 -1\nv 0 0.001 -1\nv 0 0 -0.999\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n' > $n; done
