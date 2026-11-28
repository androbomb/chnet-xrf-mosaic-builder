# Deployment status

All five recipes are **NOT TESTED** and target the M0 scaffold only:
`how_to_deploy_uv.md`, `how_to_deploy_pip.md`, `how_to_deploy_docker.md`,
`how_to_deploy_wslc.md`, `how_to_deploy_apptainer.md`.

Do not deploy a multi-user service until WebDAV SSRF/secret handling,
filesystem confinement, per-user Dash session stores, output locations and
memory/resource controls have all passed security tests. Do not claim a
remote exporter is functional on the basis of an in-memory numerical test.
