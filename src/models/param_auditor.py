"""Audit parameter counts, declared model licenses and configured local endpoints.

Enforces the 4B cap and approved-license list for registered components, and
validates registered inference endpoints against the local-only policy. SDK
imports are informational. This is not a network sandbox and cannot establish
that arbitrary code has made no proprietary API calls.
"""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import sys
from typing import Any
from urllib.parse import urlsplit


class ParameterBudgetExceededError(RuntimeError):
    """Raised when combined neural parameters exceed the 4,000,000,000 (4B) cap."""


class ProprietaryAPIViolationError(RuntimeError):
    """Raised when a configured inference endpoint violates the local-only policy."""


APPROVED_OPEN_LICENSES = {
    "mit",
    "apache-2.0",
    "apache 2.0",
    "bsd-3-clause",
    "bsd-2-clause",
    "cc-by-4.0",
    "openrail",
}

AI_SDK_MODULES = (
    "openai",
    "anthropic",
    "google.generativeai",
    "cohere",
)


@dataclass(slots=True)
class ComponentAuditEntry:
    role: str
    model_name: str
    license_name: str
    param_count: int
    counted_mode: str  # "exact_pytorch" or "declared_architecture"
    dtype: str


class PipelineComplianceAuditor:
    """Tracks every neural module in the CIR pipeline and enforces <= 4B cap."""

    MAX_BUDGET: int = 4_000_000_000

    def __init__(self, max_budget: int = MAX_BUDGET) -> None:
        if max_budget > self.MAX_BUDGET:
            raise ValueError(
                f"Cannot set max_budget ({max_budget:,}) above CS419 hard limit "
                f"({self.MAX_BUDGET:,})."
            )
        self.max_budget = max_budget
        self.entries: list[ComponentAuditEntry] = []
        self.local_inference_endpoints: list[str] = []

    @staticmethod
    def count_pytorch_parameters(module: Any) -> int | None:
        if module is None:
            return None
        if hasattr(module, "parameters") and callable(module.parameters):
            return int(sum(int(p.numel()) for p in module.parameters()))
        return None

    def register_component(
        self,
        role: str,
        model_name: str,
        license_name: str,
        declared_params: int,
        torch_module: Any = None,
        dtype: str = "bfloat16",
    ) -> ComponentAuditEntry:
        lic_norm = license_name.strip().lower()
        if lic_norm not in APPROVED_OPEN_LICENSES:
            raise ValueError(
                f"Component '{model_name}' has unverified license '{license_name}'. "
                f"Approved open licenses: {sorted(APPROVED_OPEN_LICENSES)}"
            )

        exact_count = self.count_pytorch_parameters(torch_module)
        final_count = exact_count if exact_count is not None else int(declared_params)
        mode = "exact_pytorch" if exact_count is not None else "declared_architecture"

        entry = ComponentAuditEntry(
            role=role,
            model_name=model_name,
            license_name=license_name,
            param_count=final_count,
            counted_mode=mode,
            dtype=dtype,
        )
        self.entries.append(entry)
        self.verify_all()
        return entry

    def add_audited_component(self, component: dict[str, Any]) -> ComponentAuditEntry:
        """Re-adds an entry produced by `to_dict()` in another process (two-phase runs).

        Keeps the original `counted_mode` (e.g. `exact_pytorch` measured where the
        model was actually loaded) and re-checks license + the 4B cap.
        """
        lic = str(component["license"])
        if lic.strip().lower() not in APPROVED_OPEN_LICENSES:
            raise ValueError(f"Component '{component['model_name']}' has unverified license '{lic}'.")
        entry = ComponentAuditEntry(
            role=str(component["role"]),
            model_name=str(component["model_name"]),
            license_name=lic,
            param_count=int(component["parameters"]),
            counted_mode=str(component["counted_mode"]),
            dtype=str(component["dtype"]),
        )
        self.entries.append(entry)
        self.verify_all()
        return entry

    @property
    def total_parameters(self) -> int:
        return sum(e.param_count for e in self.entries)

    @property
    def remaining_budget(self) -> int:
        return self.max_budget - self.total_parameters

    @staticmethod
    def validate_local_inference_endpoint(endpoint: str) -> None:
        """Validate a client destination before constructing/calling a local SDK.

        This checks configuration, not arbitrary network traffic or redirects.
        Public model/package downloads are outside the inference-endpoint policy.
        """
        valid = False
        try:
            parsed = urlsplit(endpoint)
            host = parsed.hostname
            # Access port explicitly so malformed port strings are rejected.
            port = parsed.port
            loopback = host == 'localhost'
            if host and not loopback:
                try:
                    loopback = ipaddress.ip_address(host).is_loopback
                except ValueError:
                    loopback = False
            valid = (parsed.scheme in {'http', 'https'} and loopback
                     and parsed.username is None and parsed.password is None
                     and not parsed.query and not parsed.fragment and port != 0)
        except (TypeError, ValueError, AttributeError):
            pass
        if not valid:
            # Never echo a possibly secret-bearing URL into logs.
            raise ProprietaryAPIViolationError(
                'Inference clients must use an HTTP(S) loopback endpoint without credentials, '
                'query or fragment. External AI services and cloud fallback are prohibited.'
            )

    def register_local_inference_endpoint(self, endpoint: str) -> None:
        self.validate_local_inference_endpoint(endpoint)
        if endpoint not in self.local_inference_endpoints:
            self.local_inference_endpoints.append(endpoint)

    def verify_no_proprietary_apis(self) -> None:
        """Recheck registered destinations; SDK imports alone are permitted.

        Call sites must register endpoints before creating/using clients. This
        auditor is not a network sandbox and cannot prove absence of API calls.
        """
        for endpoint in self.local_inference_endpoints:
            self.validate_local_inference_endpoint(endpoint)

    def verify_all(self) -> dict[str, Any]:
        self.verify_no_proprietary_apis()
        total = self.total_parameters
        if total > self.max_budget:
            breakdown = ", ".join(
                f"{e.role} ({e.model_name}): {e.param_count:,}" for e in self.entries
            )
            raise ParameterBudgetExceededError(
                f"STRICT RULE VIOLATION: Combined neural parameters ({total:,} = "
                f"{total / 1e9:.3f}B) exceed CS419 4B limit ({self.max_budget:,})! "
                f"Breakdown: {breakdown}"
            )
        return self.to_dict()

    def to_dict(self) -> dict[str, Any]:
        total = self.total_parameters
        return {
            "compliant": total <= self.max_budget,
            "total_parameters": total,
            "total_billions": round(total / 1e9, 4),
            "max_budget": self.max_budget,
            "remaining_parameters": self.remaining_budget,
            "utilization_pct": round(100.0 * total / self.max_budget, 2),
            "inference_api_policy": {
                "mode": "local_only",
                "imported_sdk_modules": [m for m in AI_SDK_MODULES if m in sys.modules],
                "registered_local_endpoints": list(self.local_inference_endpoints),
                "scope": "configuration validation; not a network sandbox",
            },
            "components": [
                {
                    "role": e.role,
                    "model_name": e.model_name,
                    "license": e.license_name,
                    "parameters": e.param_count,
                    "parameters_millions": round(e.param_count / 1e6, 2),
                    "counted_mode": e.counted_mode,
                    "dtype": e.dtype,
                }
                for e in self.entries
            ],
        }

    def to_markdown_table(self) -> str:
        lines = [
            "| Pipeline Role | Model / Module | License | Precision | Parameters | % of 4B Cap |",
            "| :--- | :--- | :---: | :---: | ---: | ---: |",
        ]
        for e in self.entries:
            pct = 100.0 * e.param_count / self.max_budget
            lines.append(
                f"| {e.role} | `{e.model_name}` | {e.license_name} | `{e.dtype}` | "
                f"{e.param_count:,} ({e.param_count / 1e9:.3f}B) | {pct:.1f}% |"
            )
        total = self.total_parameters
        total_pct = 100.0 * total / self.max_budget
        lines.append(
            f"| **TOTAL** | **All Neural Models** | **Open-Weight** | — | "
            f"**{total:,} ({total / 1e9:.3f}B)** | **{total_pct:.1f}% (PASS ≤ 4B)** |"
        )
        return "\n".join(lines)
