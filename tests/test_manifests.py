"""Static checks for deploy/k8s.

A deliberately small kustomize renderer covers exactly the features the
overlays use (resources, namespace, images, configMapGenerator incl. merge,
JSON6902 patches by kind/name). CI additionally renders the overlays with the
real ``kubectl kustomize``; these tests make the security/OpenShift
invariants executable locally without any cluster tooling.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
K8S = ROOT / "deploy" / "k8s"
OVERLAYS = ["dev", "openshift"]

Doc = dict[str, Any]


def _load_all(path: Path) -> list[Doc]:
    return [d for d in yaml.safe_load_all(path.read_text(encoding="utf-8")) if d]


def _json_patch(doc: Doc, ops: list[Doc]) -> None:
    for op in ops:
        *parents, leaf = [p for p in op["path"].split("/") if p]
        node: Any = doc
        for part in parents:
            node = node[int(part)] if isinstance(node, list) else node[part]
        if op["op"] in ("add", "replace"):
            if op["op"] == "replace":
                assert leaf in node, f"replace of missing path {op['path']}"
            node[leaf] = op["value"]
        elif op["op"] == "remove":
            del node[leaf]
        else:  # pragma: no cover - not used by the overlays
            raise AssertionError(f"unsupported op {op['op']}")


def _configmap_name(name: str, data: dict[str, str]) -> str:
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:10]
    return f"{name}-{digest}"


def render_unhashed(kdir: Path) -> tuple[list[Doc], dict[str, dict[str, str]]]:
    kust = yaml.safe_load((kdir / "kustomization.yaml").read_text(encoding="utf-8"))
    docs: list[Doc] = []
    gens: dict[str, dict[str, str]] = {}
    for res in kust.get("resources", []):
        target = (kdir / res).resolve()
        if target.is_dir():
            d, g = render_unhashed(target)
            docs.extend(d)
            gens.update(g)
        else:
            docs.extend(_load_all(target))
    _apply(kust, docs, gens)
    return docs, gens


def _apply(kust: Doc, docs: list[Doc], gens: dict[str, dict[str, str]]) -> None:
    for gen in kust.get("configMapGenerator", []):
        literals = dict(lit.split("=", 1) for lit in gen.get("literals", []))
        if gen.get("behavior") == "merge":
            assert gen["name"] in gens, f"merge into unknown generator {gen['name']}"
            gens[gen["name"]].update(literals)
        else:
            assert gen["name"] not in gens, f"duplicate generator {gen['name']}"
            gens[gen["name"]] = literals
    for patch in kust.get("patches", []):
        tgt = patch["target"]
        matches = [
            d for d in docs if d["kind"] == tgt["kind"] and d["metadata"]["name"] == tgt["name"]
        ]
        assert matches, f"patch target {tgt} not found"
        for d in matches:
            _json_patch(d, yaml.safe_load(patch["patch"]))
    for doc in docs:
        if kust.get("namespace"):
            doc["metadata"]["namespace"] = kust["namespace"]
        for c in _containers(doc):
            for img in kust.get("images", []):
                if c["image"].split(":")[0] == img["name"]:
                    c["image"] = f"{img.get('newName', img['name'])}:{img.get('newTag', 'latest')}"


def render(kdir: Path) -> list[Doc]:
    """Render a kustomization: resources/patches/images, then generated ConfigMaps."""
    kust = yaml.safe_load((kdir / "kustomization.yaml").read_text(encoding="utf-8"))
    docs, gens = render_unhashed(kdir)
    names = {name: _configmap_name(name, data) for name, data in gens.items()}
    for name, data in gens.items():
        cm: Doc = {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": names[name]},
            "data": data,
        }
        if kust.get("namespace"):
            cm["metadata"]["namespace"] = kust["namespace"]
        docs.append(cm)
    for doc in docs:
        for c in _containers(doc):
            for src in c.get("envFrom", []):
                ref = src.get("configMapRef")
                if ref and ref["name"] in names:
                    ref["name"] = names[ref["name"]]
    return docs


def _pod_spec(doc: Doc) -> Doc | None:
    if doc.get("kind") == "Deployment":
        spec: Doc = doc["spec"]["template"]["spec"]
        return spec
    return None


def _containers(doc: Doc) -> list[Doc]:
    spec = _pod_spec(doc)
    if spec is None:
        return []
    return [*spec.get("initContainers", []), *spec.get("containers", [])]


def _one(docs: list[Doc], kind: str) -> Doc:
    found = [d for d in docs if d["kind"] == kind]
    assert len(found) == 1, f"expected one {kind}, got {len(found)}"
    return found[0]


def _walk_keys(node: Any) -> list[str]:
    if isinstance(node, dict):
        return [k for k, v in node.items() for k in (k, *_walk_keys(v))]
    if isinstance(node, list):
        return [k for item in node for k in _walk_keys(item)]
    return []


@pytest.fixture(params=OVERLAYS)
def rendered(request: pytest.FixtureRequest) -> tuple[str, list[Doc]]:
    return request.param, render(K8S / "overlays" / request.param)


def test_every_yaml_file_parses() -> None:
    files = sorted(K8S.rglob("*.yaml"))
    assert len(files) >= 10
    for f in files:
        assert _load_all(f), f"{f} is empty"


def test_no_secret_is_rendered_and_example_has_placeholders_only() -> None:
    for overlay in OVERLAYS:
        assert all(d["kind"] != "Secret" for d in render(K8S / "overlays" / overlay))
    example = _load_all(K8S / "secret.example.yaml")[0]
    assert set(example["stringData"].values()) == {"REPLACE_ME"}


def test_pod_security_is_openshift_restricted_compatible(rendered: tuple[str, list[Doc]]) -> None:
    _, docs = rendered
    deploy = _one(docs, "Deployment")
    spec = _pod_spec(deploy)
    assert spec is not None
    keys = _walk_keys(deploy)
    # Fixed IDs would be rejected by restricted-v2 (UID comes from the namespace range).
    for forbidden in ("runAsUser", "runAsGroup", "fsGroup", "privileged", "hostNetwork"):
        assert forbidden not in keys
    assert spec["securityContext"]["runAsNonRoot"] is True
    assert spec["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"
    assert spec["automountServiceAccountToken"] is False
    for c in _containers(deploy):
        sc = c["securityContext"]
        assert sc["allowPrivilegeEscalation"] is False
        assert sc["readOnlyRootFilesystem"] is True
        assert sc["capabilities"]["drop"] == ["ALL"]
        assert "limits" in c["resources"]
        assert "requests" in c["resources"]
        mounts = {m["mountPath"]: m["name"] for m in c["volumeMounts"]}
        assert mounts["/tmp"] == "tmp"
    volumes = {v["name"]: v for v in spec["volumes"]}
    assert "emptyDir" in volumes["tmp"]
    assert "emptyDir" in volumes["index"]


def test_probes_ports_and_service_wiring(rendered: tuple[str, list[Doc]]) -> None:
    _, docs = rendered
    deploy = _one(docs, "Deployment")
    spec = _pod_spec(deploy)
    assert spec is not None
    api = next(c for c in spec["containers"] if c["name"] == "api")
    assert api["ports"] == [{"name": "http", "containerPort": 8080, "protocol": "TCP"}]
    assert api["livenessProbe"]["httpGet"]["path"] == "/healthz"
    assert api["readinessProbe"]["httpGet"]["path"] == "/readyz"
    assert api["startupProbe"]["httpGet"]["path"] == "/healthz"
    index_mount = next(m for m in api["volumeMounts"] if m["name"] == "index")
    assert index_mount["readOnly"] is True

    pod_labels = deploy["spec"]["template"]["metadata"]["labels"]
    selector = deploy["spec"]["selector"]["matchLabels"]
    assert selector.items() <= pod_labels.items()

    svc = _one(docs, "Service")
    assert svc["spec"]["selector"].items() <= pod_labels.items()
    assert svc["spec"]["ports"][0]["targetPort"] == "http"

    pdb = _one(docs, "PodDisruptionBudget")
    assert pdb["spec"]["selector"]["matchLabels"].items() <= pod_labels.items()

    hpa = _one(docs, "HorizontalPodAutoscaler")
    assert hpa["spec"]["scaleTargetRef"]["name"] == deploy["metadata"]["name"]
    assert hpa["spec"]["minReplicas"] <= hpa["spec"]["maxReplicas"]


def test_config_and_secret_references(rendered: tuple[str, list[Doc]]) -> None:
    _, docs = rendered
    cm = _one(docs, "ConfigMap")
    deploy = _one(docs, "Deployment")
    for c in _containers(deploy):
        assert c["envFrom"][0]["configMapRef"]["name"] == cm["metadata"]["name"]
        for env in c.get("env", []):
            ref = env["valueFrom"]["secretKeyRef"]
            assert ref["name"] == "trade-llm-assistant-llm"
            assert ref["optional"] is True
    assert cm["data"]["TRADE_ASSISTANT_INDEX"] == "/app/index"


def test_everything_is_namespaced_by_the_overlay(rendered: tuple[str, list[Doc]]) -> None:
    _, docs = rendered
    namespaces = {d["metadata"].get("namespace") for d in docs}
    assert len(namespaces) == 1
    assert None not in namespaces


def test_dev_overlay_uses_ingress_and_runs_offline() -> None:
    docs = render(K8S / "overlays" / "dev")
    kinds = {d["kind"] for d in docs}
    assert "Ingress" in kinds
    assert "Route" not in kinds
    ingress = _one(docs, "Ingress")
    backend = ingress["spec"]["rules"][0]["http"]["paths"][0]["backend"]["service"]
    assert backend == {"name": "trade-llm-assistant", "port": {"name": "http"}}
    cm = _one(docs, "ConfigMap")["data"]
    assert cm["TRADE_ASSISTANT_PROVIDER"] == "fake"
    assert cm["TRADE_ASSISTANT_EMBED_BACKEND"] == "hash"
    pdb = _one(docs, "PodDisruptionBudget")["spec"]
    assert "minAvailable" not in pdb
    assert pdb["maxUnavailable"] == 1
    assert _one(docs, "Deployment")["spec"]["replicas"] == 1


def test_openshift_overlay_uses_route_with_edge_tls() -> None:
    docs = render(K8S / "overlays" / "openshift")
    kinds = {d["kind"] for d in docs}
    assert "Route" in kinds
    assert "Ingress" not in kinds
    route = _one(docs, "Route")
    assert route["spec"]["to"] == {"kind": "Service", "name": "trade-llm-assistant", "weight": 100}
    assert route["spec"]["port"]["targetPort"] == "http"
    assert route["spec"]["tls"]["termination"] == "edge"
    images = {c["image"] for c in _containers(_one(docs, "Deployment"))}
    assert len(images) == 1
    assert images.pop().startswith("image-registry.openshift-image-registry.svc:5000/")


def test_core_kinds_validate_against_kubernetes_schemas(rendered: tuple[str, list[Doc]]) -> None:
    kv = pytest.importorskip("kubernetes_validate", reason="kubernetes-validate not installed")
    _, docs = rendered
    for doc in docs:
        if doc["apiVersion"].startswith("route.openshift.io"):
            continue  # OpenShift CRD, not in upstream schemas
        kv.validate(copy.deepcopy(doc), kv.latest_version(), strict=True)
