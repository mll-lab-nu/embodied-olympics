# ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra: soccer_ssl's practice player image. The soccer_ssl world (the sport's
# simulator image, MuJoCo on CPU) plus TIGERs Mannheim's Sumatra, the AI of the RoboCup SSL Division A champions: the
# practice player (sports/soccer_ssl/practice_player/champion.py), the held-out level 4 (opponents/sumatra.py) and
# the exhibition seat (tools/ssl_tigers/). Public from the 11-09 release on: TIGERs Mannheim allowed us to use and
# redistribute Sumatra under their licence (email 2026-11-03; Chi 11-04).
#
# Third-party parts are fetched and built at image build time; none of them is stored in our repository:
#   * Sumatra (github.com/TIGERs-Mannheim/Sumatra, pinned commit, unmodified): TIGERs Mannheim's own licence,
#     "educational, research or non-commercial purpose ... NOT allowed to sell this data or use it for any commercial
#     purpose" (/opt/ssl/sumatra/LICENSE, verbatim from the source). Used as a separate program (UDP / protobuf only,
#     no linking). /opt/ssl/NOTICE credits TIGERs Mannheim and states upstream, commit and "unmodified".
#   * The libraries Sumatra's Gradle build bundles (/opt/ssl/sumatra/lib) and the Temurin JDK: each under its own
#     licence, listed in /opt/ssl/THIRD_PARTY.md (third_party.py, generated from the build's POMs). Some are GPL / LGPL
#     (smile, the game controller, infonode, fuzzywuzzy, jide-oss, ...): their source and Sumatra's own source at the
#     commit are in /opt/ssl/src (sources.txt, SHA256SUMS).
#   * The SSL .proto files (ssl-game-controller, ssl-simulation-protocol; GPL-3.0, pinned commits): compiled to Python
#     here (build_protos.py) for the adapter's wire format; the generated modules, their .proto sources and both
#     licence files stay in /opt/sslproto.
# Our code is not in the image: it is mounted at run time (-v <worktree>:/repo:ro; apptainer --bind; the practice
# player's tree in compose).
#
#   tools/build_images.sh olympiad-ssl-sumatra
#     (= docker build -t ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra:0.1.0 -f tools/images/olympiad-ssl-sumatra/Dockerfile
#        tools/images/olympiad-ssl-sumatra)
# Publish (the release step only): docker push ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra:0.1.0, then set the
# package's visibility to public on GitHub (web UI). The tasks pin the image ID (tools/images/digests.json); a pull
# gives the same ID.
ARG SUMATRA_COMMIT=496376d77d9e208736257f4410ad1dd5ca9cf72d
ARG GC_COMMIT=e267c58abfe351b4051cd28e9380e60de6c028bb
ARG SIMPROTO_COMMIT=65ad6148671a2b1ead58be0b625ca0f8d269ced8

# Temurin 25.0.5+8: the JDK of the internal image (eao-internal/ssl-tigers, 11-01) the practice player was validated on
FROM docker.io/library/eclipse-temurin:25.0.5_8-jdk@sha256:83f4a7fc27df94dcc7b8de04d14cbbba8da14406f921e966969c3b09000aa507 AS sumatra
ARG SUMATRA_COMMIT
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN git clone -q https://github.com/TIGERs-Mannheim/Sumatra.git /src && cd /src && git checkout -q ${SUMATRA_COMMIT} \
    && test "$(git rev-parse HEAD)" = "${SUMATRA_COMMIT}"
WORKDIR /src
RUN git archive --format=tar.gz --prefix=sumatra-${SUMATRA_COMMIT}/ -o /sumatra-src.tar.gz ${SUMATRA_COMMIT}
RUN ./gradlew --no-daemon -q installDist -x test && ls build/install/sumatra

FROM docker.io/library/python:3.12-slim-bookworm AS protos
ARG GC_COMMIT
ARG SIMPROTO_COMMIT
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends git && rm -rf /var/lib/apt/lists/* \
    && pip install -q grpcio-tools==1.71.0
RUN git clone -q https://github.com/RoboCup-SSL/ssl-game-controller.git /gc && git -C /gc checkout -q ${GC_COMMIT} \
    && git clone -q https://github.com/RoboCup-SSL/ssl-simulation-protocol.git /simproto \
    && git -C /simproto checkout -q ${SIMPROTO_COMMIT} \
    && mkdir -p /out/sslproto/proto/ssl-game-controller /out/sslproto/proto/ssl-simulation-protocol \
    && cp /gc/LICENSE /out/sslproto/LICENSE.ssl-game-controller \
    && cp /simproto/LICENSE /out/sslproto/LICENSE.ssl-simulation-protocol \
    && (cd /gc/proto && find . -name '*.proto' | tar cf - -T - | tar xf - -C /out/sslproto/proto/ssl-game-controller) \
    && (cd /simproto/proto && find . -name '*.proto' | tar cf - -T - | tar xf - -C /out/sslproto/proto/ssl-simulation-protocol) \
    && printf 'ssl-game-controller https://github.com/RoboCup-SSL/ssl-game-controller %s\nssl-simulation-protocol https://github.com/RoboCup-SSL/ssl-simulation-protocol %s\n' \
        "$(git -C /gc rev-parse HEAD)" "$(git -C /simproto rev-parse HEAD)" > /out/sslproto/COMMITS
COPY build_protos.py /build_protos.py
RUN python /build_protos.py /out/sslproto /gc/proto /simproto/proto

# /opt/ssl/src: Sumatra's source at the commit and the corresponding source of the copyleft libraries it bundles
# (sources.txt), so that the image carries the source of everything it redistributes under GPL / LGPL
FROM docker.io/library/python:3.12-slim-bookworm AS sources
ARG SUMATRA_COMMIT
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends curl ca-certificates && rm -rf /var/lib/apt/lists/*
COPY sources.txt /sources.txt
COPY --from=sumatra /sumatra-src.tar.gz /src-out/sumatra-${SUMATRA_COMMIT}.tar.gz
RUN cd /src-out && grep -v '^#' /sources.txt | while read -r url name; do [ -n "$url" ] || continue; \
        curl -fsSL --retry 3 -o "${name:-$(basename "$url")}" "$url" || exit 1; done \
    && sha256sum * > SHA256SUMS && cat SHA256SUMS

# THIRD_PARTY.md from the Sumatra build's Gradle cache (the POMs name each bundled library's licence)
FROM docker.io/library/python:3.12-slim-bookworm AS notices
ARG SUMATRA_COMMIT
COPY --from=sumatra /root/.gradle/caches/modules-2/files-2.1 /gradle-files
COPY --from=sumatra /src/build/install/sumatra/lib /lib-sumatra
COPY third_party.py /third_party.py
RUN python /third_party.py /lib-sumatra /gradle-files ${SUMATRA_COMMIT} /THIRD_PARTY.md

# the soccer_ssl simulator image (sport.toml [sport] image; tools/images/digests.json)
FROM ghcr.io/mll-lab-nu/eai-olympiad:0.1.0@sha256:99255569bf68bcf27f4e4867b58bad55c1d54fe73281920882e97c310836b6c7
ARG SUMATRA_COMMIT
LABEL org.opencontainers.image.title="eai-olympiad-ssl-sumatra" \
      org.opencontainers.image.description="Embodied Olympics soccer_ssl practice player: TIGERs Mannheim's Sumatra (unmodified) with the soccer_ssl world" \
      org.opencontainers.image.licenses="LicenseRef-TIGERs-Mannheim-Sumatra AND GPL-3.0-only AND GPL-2.0-only WITH Classpath-exception-2.0" \
      org.opencontainers.image.source="https://github.com/TIGERs-Mannheim/Sumatra" \
      org.opencontainers.image.revision="${SUMATRA_COMMIT}" \
      org.opencontainers.image.vendor="TIGERs Mannheim (Sumatra); Embodied Olympics (image)"
ENV JAVA_HOME=/opt/java/openjdk PATH=/opt/java/openjdk/bin:$PATH PYTHONPATH=/opt/sslproto
RUN pip install -q protobuf==5.29.4
COPY --from=sumatra /opt/java/openjdk /opt/java/openjdk
COPY --from=sumatra /src/build/install/sumatra /opt/ssl/sumatra
COPY --from=sumatra /src/config /opt/ssl/sumatra/config
COPY --from=sumatra /src/LICENSE /opt/ssl/sumatra/LICENSE
COPY --from=sumatra /src/Readme.md /opt/ssl/sumatra/Readme.md
COPY --from=protos /out/sslproto /opt/sslproto
COPY --from=notices /THIRD_PARTY.md /opt/ssl/THIRD_PARTY.md
COPY --from=sources /src-out /opt/ssl/src
COPY NOTICE /opt/ssl/NOTICE
RUN printf '%s\n' "${SUMATRA_COMMIT}" > /opt/ssl/sumatra/COMMIT \
    && python -c "import mujoco, ssl_vision_wrapper_pb2, ssl_gc_referee_message_pb2, ssl_simulation_robot_control_pb2; print('ok', mujoco.__version__)" \
    && java -version 2>&1 | head -1 && ls /opt/ssl /opt/ssl/sumatra
WORKDIR /work
