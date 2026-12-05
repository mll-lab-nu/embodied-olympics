# The apptainer backend: reference

What a new user needs is in [QUICKSTART.md](QUICKSTART.md) ("On apptainer"). This page holds the rest; every key is
in `framework/backends/apptainer_site.example.toml`.

## Model seats

A model seat's harness is installed into its seat image beforehand on this machine (the adapter's own setup(),
docker with egress); in the match the seat has no network at all and its metering proxy in the world reaches only
its model API through an allow-listed CONNECT proxy (`[egress.allow]` per route: by default Anthropic api.anthropic.com:443,
ChatGPT chatgpt.com:443, OpenRouter openrouter.ai:443, and every vendor route of the metering proxy (Google, Kimi,
DeepSeek: their upstreams and sign-in hosts, read from `players/metering/think_proxy.py` `VENDOR_ROUTES`); Azure and
self-hosted endpoints are yours to add, in `[egress.allow]` or `EO_SELFHOST_ROUTES`). A credential FILE may be `remote:PATH`, a file on the
site's submit side that is read only there.

```bash
./eo run --backend apptainer --scheduler slurm --site SITE.toml --task drone-duel-engineer \
         --entry A=<entry> --entry B=<entry> \
         --credential A:<VARIABLE>=<file>[:<variable in the file>] --credential B:<VARIABLE>=<file>
```

A subscription whose login the seat's harness reads itself (Antigravity, Kimi Code: `login_dir` in your credentials
file, `players/credentials.example.toml`) is bound read-only into the seat driver's step from `login_dir`, the same
path on the node as on this machine. When the nodes do not see that path (a remote site reached over ssh), place a
copy of the login folder on the site yourself (directory mode 700, each file 600, outside the site's work directory)
and name it in the vendor's table:

```toml
[google]
mode = "subscription"
login_dir = "~/.google-eo"                        # this machine's login (optional with remote_login_dir; checked here)
remote_login_dir = "/home/<you>/.google-eo"       # the copy on the site: an absolute path on its submit side and nodes
```

The apptainer backend then binds `remote_login_dir` and checks it on the site: the pre-start check on the submit side
(the folder exists, holds the vendor's required login files, nobody but its owner can read the folder or a login file,
and it lies outside the site's work directory and, when the submit side is this machine, outside the repository), and
the job on the node before any seat starts (the same test; a failure ends the job during provisioning with one
sentence). With `remote_login_dir` alone, nothing is read on this machine and the other backends refuse that vendor.
The backend never copies a login folder to the site.

## GPU seats

GPU-tier tasks: a seat whose compose service reserves a GPU gets one GPU in its own job step (`[gpu] gres`, e.g.
`gpu:{n}`); the seat and its practice see that GPU only, the world and the other sidecars get none (`--gres=none`).
`[gpu] isolation`: `nvccli` (default with the local scheduler; apptainer `--nvccli` with `NVIDIA_VISIBLE_DEVICES` =
the seat's GPU or MIG instance, so nvidia-container-cli, which must be installed on the node, puts only that device
into the container) or `nv` (default under Slurm; `--nv` shows every GPU and MIG instance of the node, so only for a
scheduler whose device cgroup hides the others). Before anything of the entrant runs, a probe inside the seat checks
nvidia-smi, the driver (`[gpu] min_driver`, default 580: the training kit's PyTorch is a CUDA 13 build
([gpu_training_kit.md](gpu_training_kit.md))),
the GPU stack's cache directories, a small PyTorch CUDA operation when the image has PyTorch, and every GPU / MIG
instance it can create a CUDA context on: more than it was given fails the Run (`platform/gpu.json` keeps the
evidence).
Big seat images (several GB of training stack) are converted once; `build = "local"` builds the SIF here.

## Many runs at once

Many runs on one ssh site at once: sshd caps the sessions on one connection (MaxSessions), so a few dozen runs
sharing the site's connection get "Session open refused by peer". With `ssh_multiplex = true`, opt in per run with
`EO_SSH_CONTROL_TAG=<tag>` (letters, digits, `_`, `-`): that run opens its own multiplexed connection
(`~/.ssh/eo-cm-<tag>-%C`); without it every run shares one, as before. Only for a key-authenticated site, where a
new connection opens unattended. A site whose connection you open yourself (password + 2FA, a ControlMaster in your
ssh config) keeps `ssh_multiplex = false` and its one shared connection; the tag is then ignored, with a warning.

## Long series on a cluster

Start a series driver (`./eo series run ... --backend apptainer --scheduler slurm`) under `tmux` or `nohup` on the
submit side: a dropped ssh session then changes nothing (tmux keeps the session; nohup has the hang-up ignored). In a
bare ssh shell the hang-up stops the driver cleanly (the Run's job is cancelled and the Run sealed void, no try
counted, exit 130; start the same command again). A driver killed without warning (out of memory, a reboot) can leave
the job playing the match. The next
start then refuses with one line naming the job: `scancel <job>` (or let it end); once the job is gone, start the same
command again with `--abandon-running` (the driver asks the scheduler and refuses while the job is still listed; when
the scheduler cannot tell, check `squeue -j <job>` yourself and add `--abandon-unverified`).

## Scheduler queries, image builds and checks

- One `squeue -u $USER` per `[slurm] poll_s` (default 300 s, at least 60; `EO_SLURM_POLL_S`) for every match driver
on this machine, shared through a locked cache (`EO_SLURM_CACHE_DIR`). A job's start is also seen from its own
output file, its end from `status/done.json`. `EO_APPTAINER_POLL_S` (default 3 s) is how often a running match's
status files are read over ssh.
- `build` (opt-in per site; default `remote`): `remote` (the submit side's apptainer), `local` (this machine's apptainer; the SIF is copied), `job` (the
docker archive is copied to the store and converted, hashed and given its provenance by a short job: 4 CPUs,
16 GiB, at most `[slurm] build_time`, default 1 h).
- Temporary and cache files of every build, probe and job stay under the site's `build_tmp` (default `<workdir>/tmp`,
cache in its `cache/`) for both tool families: the backend sets `APPTAINER_TMPDIR` / `APPTAINER_CACHEDIR` and
`SINGULARITY_TMPDIR` / `SINGULARITY_CACHEDIR` alike (Singularity 3.x reads only its own names and would otherwise
fill `$HOME/.singularity/cache`).
- `verify` (opt-in per site; default `submit`): `submit` (the submit side hashes every SIF once per run) or `job` (the match's job checks every SIF
against its provenance on its node before any container starts; a mismatch fails the job and voids the Run).
