# eai-<base>-native: a sim image plus the core's native modules (core/native/*.c, core 0.5.41), built against that
# image's own Python and MuJoCo. The base's Python stack stays byte-identical (one extra layer), so a world plays
# exactly as in the base image, only faster where core/natives.py finds a module:
#   _ro_fastenc  replies' seed scrub + JSON encoding      _ro_fastdec  the client's reply reader (practice tools)
#   _ro_traj     soccer_ssl's move planner                _ro_sslstep  soccer_ssl's physics loop and step helpers
# A module that does not build fails the build (build.py --strict); check.py loads every one as the world does.
# Built by tools/images/native/build.sh (the context: this directory plus core/native/), never by hand.
ARG BASE
FROM ${BASE} AS build
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY native/ /tmp/eo-native-src/core/native/
RUN mkdir -p /opt/eo-native && python3 /tmp/eo-native-src/core/native/build.py --flat /opt/eo-native --strict --cc gcc

FROM ${BASE}
COPY --from=build /opt/eo-native/ /opt/eo-native/
COPY check.py /opt/eo-native/check.py
RUN cp /opt/eo-native/_ro_*.so "$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["platlib"])')/" \
    && python3 /opt/eo-native/check.py
