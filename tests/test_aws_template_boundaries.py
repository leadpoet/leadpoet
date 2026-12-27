"""AWS template boundaries that docs/production-access.md used to state in prose."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = sorted((ROOT / "deploy" / "aws").rglob("*.yml"))
PUBLIC = {"0.0.0.0/0", "::/0"}
ADMIN_PORTS = {22, 5432}


class _CloudFormationLoader(yaml.SafeLoader):
    pass


_CloudFormationLoader.add_constructor("!Ref", lambda loader, node: {"Ref": loader.construct_scalar(node)})
_CloudFormationLoader.add_multi_constructor("!", lambda loader, tag, node: None)


def _load(path):
    return yaml.load(path.read_text(encoding="utf-8"), Loader=_CloudFormationLoader) or {}


def _ingress_rules(template):
    for resource in (template.get("Resources") or {}).values():
        props = resource.get("Properties") or {}
        if resource.get("Type") == "AWS::EC2::SecurityGroupIngress":
            yield props
        if resource.get("Type") == "AWS::EC2::SecurityGroup":
            yield from props.get("SecurityGroupIngress") or []


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_template_opens_ssh_or_postgres_to_the_internet(path):
    for rule in _ingress_rules(_load(path)):
        source = rule.get("CidrIp") or rule.get("CidrIpv6")
        low, high = rule.get("FromPort"), rule.get("ToPort")
        if not isinstance(source, str) or source not in PUBLIC:
            continue
        if not isinstance(low, int) or not isinstance(high, int):
            pytest.fail(f"{path.name}: public ingress without fixed ports")
        assert not any(low <= port <= high for port in ADMIN_PORTS), f"{path.name}: {rule}"


def test_production_database_is_private_encrypted_and_recoverable():
    template = _load(ROOT / "deploy" / "aws" / "subnet-database-foundation.yml")
    databases = [r for r in template["Resources"].values() if r.get("Type") == "AWS::RDS::DBInstance"]
    assert databases
    for database in databases:
        assert database.get("DeletionPolicy") == "Retain"
        assert database.get("UpdateReplacePolicy") == "Retain"
        props = database["Properties"]
        assert props["DeletionProtection"] is True
        assert props["PubliclyAccessible"] is False
        assert props["StorageEncrypted"] is True
        assert props["ManageMasterUserPassword"] is True
        assert "MasterUserPassword" not in props
        assert props["BackupRetentionPeriod"] >= 14
        group = template["Resources"][props["DBParameterGroupName"]["Ref"]]
        assert group["Type"] == "AWS::RDS::DBParameterGroup"
        assert str(group["Properties"]["Parameters"]["rds.force_ssl"]) == "1"
