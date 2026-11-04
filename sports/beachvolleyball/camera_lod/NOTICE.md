Camera-only copies of the Unitree G1 visual meshes the sport's world uses (bodies/unitree_g1/meshes, the "standard"
level of detail; same names and licence as those, bodies/unitree_g1/LICENSE), for the players' cameras only (sport.toml
[observation.camera_lod]; the physics, the collision geometry and the spectators' video use the full meshes).

The 27 `.stl` files are made from those standard meshes (2026-11-02, revision 22; 15 mm from 2026-11-01): every mesh of
500 faces or more (logo_link.stl kept) replaced by the candidate with the fewest faces among quadric decimation to 3-60 %
of its faces and vertex clustering (pitch 1-12 % of the mesh's extent) whose two-way deviation is at most 40 mm: every
original vertex and face centre lies within 40 mm of the simplified surface and every simplified vertex within 40 mm of
the original one (so a gap the clustering opens is at most about 8 cm across). Tools: trimesh 5.1.1 +
fast-simplification 0.2.0 (those of renderers/presentation/lod.py). The 27 meshes go from 60 004 to 4 182 faces (6 701
in the 15 mm set; a G1 in this scene 63 k -> 7.0 k faces); the largest deviation is 39.9 mm (right_shoulder_pitch_link),
the rubber hands' 13.5 mm, the head's 31 mm. A head camera's pixel (424 x 240, 42.5 degree vertical field of view) is
about 3 mm at 1 m and 6-26 mm at the usual 2-8 m to the other robots: up to about 6 pixels at a partner within about
2 m (its limbs look faceted), about 3 pixels at 4 m. Why 40 mm: on cluster A's Xeon 8592+ a head tile (2 llvmpipe threads)
takes 9.7 ms instead of 10.5 with the 15 mm set; over 60 frames of a match at 640 x 360 1.7 % of the pixels differ (at
the robots' edges).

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

`sky.png` is the players' cameras' sky (2026-11-02; `sea.png` too until the g4 measurement below put the sea back): the sky one pixel per face of scene/sky.png's
3 x 4 layout (each face's mean colour: the sides (147, 176, 214), (133, 167, 211), (139, 171, 212), (163, 187, 217), the
top (95, 142, 217), the bottom (158, 183, 204)), the sea one pixel of scene/sea.png's mean colour (233, 233, 233; its
materials sea_near and sea_far tint it as before): flat colours, without the sky's gradient and the waves. Why: a flat
image compresses faster: on cluster A's Xeon 8592+ a frame's PNG (level 1, two tiles) takes 4.6 ms instead of 6.5 (80 KB
instead of 141) and a tile 0.2 ms less; 24 % of the pixels differ (the sky and the sea).

The players' image with the 40 mm meshes, the flat sky and the flat sea against the 15 mm meshes and the full sky and
sea (2026-11-02, 60 frames each of a recorded single (seat A) and duel (seat B) match, 120 tiles each): 25.5 % and
26.0 % of the pixels differ, and the ball's and the windsocks' masks (builtin_players.yellow, orange: all the camera
reference reads of an image) differ in no pixel, so the reference reads the same frames the same.

Measured again on the release machine type (2026-11-02, GCP g4-standard-48, AMD EPYC 9B45; the user's rule of 11-02
16:09: a picture item stays out of the players' images only if leaving it out measurably saves time): a seat's frame
of a duel (40 states, steps 200-980 of seed 1, 5 rounds interleaved, 2 render processes of 2 llvmpipe threads on 4
CPUs, the PNG included), each item put back alone, p50 / p99 ms and the mean paired difference: now 7.17 / 8.87;
the full G1 meshes 15.80 / 19.70 (+8.55); the 15 mm meshes 7.72 / 9.36 (+0.48); the dressing 11.81 / 14.63 (+4.53);
the sand's grain 8.29 / 11.57 (+1.15); the full sky 11.74 / 13.29 (+4.48); the full sea 7.18 / 8.88 (+0.00, standard
error 0.03; again in a second run: +0.00); msaa 4 10.07 / 15.97 (+2.8). So the sea is drawn as it is (sea.png
removed); every other item stays out. Script and data: task 30's bench_vis.py (progress/reports/30-bv-card details).
