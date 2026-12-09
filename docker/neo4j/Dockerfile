# PolicyPilot graph store (Task 15): the official Neo4j Community image, built locally.
#
# Workflow: Docker Hub official image -> this Dockerfile -> `docker compose build neo4j`
#           -> local image policypilot-neo4j:5.26.34 -> container (compose.yaml).
#
# The base is pinned by version AND digest, so a rebuild can never silently pick up a different
# Neo4j. LightRAG 1.5.8 needs Neo4j driver 5.x/6.x and works on Community Edition; APOC stays off.
# Nothing is installed or copied: the build context (see .dockerignore, an allowlist) never holds
# .env, and no credential is a build argument. The password is read only when the container
# starts (compose.yaml derives NEO4J_AUTH from NEO4J_USERNAME / NEO4J_PASSWORD).
FROM neo4j:5.26.34-community@sha256:0bf0ec1c55ca60ea3841fe33615921909b3dd355cd77c1f37ef121fb7192cc88

LABEL org.opencontainers.image.title="policypilot-neo4j" \
      org.opencontainers.image.description="Neo4j 5.26.34 Community for PolicyPilot (Task 15)" \
      org.opencontainers.image.base.name="docker.io/library/neo4j:5.26.34-community"
