"""SDK imports do not imply cloud use; inference endpoints must stay local."""
from __future__ import annotations

import sys
from types import ModuleType
import unittest
from unittest.mock import patch

from src.models.param_auditor import (
    PipelineComplianceAuditor, ProprietaryAPIViolationError, ParameterBudgetExceededError,
)


class TestLocalInferencePolicy(unittest.TestCase):
    def test_transitive_sdk_imports_are_allowed_and_reported(self) -> None:
        with patch.dict(sys.modules, {'openai': ModuleType('openai'), 'anthropic': ModuleType('anthropic')}):
            result = PipelineComplianceAuditor().verify_all()
            self.assertIn('openai', result['inference_api_policy']['imported_sdk_modules'])
            self.assertIn('anthropic', result['inference_api_policy']['imported_sdk_modules'])

    def test_loopback_http_clients_are_allowed(self) -> None:
        audit = PipelineComplianceAuditor()
        for endpoint in ['http://127.0.0.1:8000/v1', 'http://localhost:8000', 'http://[::1]:8000/v1']:
            audit.register_local_inference_endpoint(endpoint)
        self.assertEqual(len(audit.verify_all()['inference_api_policy']['registered_local_endpoints']), 3)

    def test_cloud_spoofed_and_malformed_endpoints_are_rejected(self) -> None:
        for endpoint in ['https://api.openai.com/v1', 'https://api.anthropic.com',
                         'http://localhost.evil.test/v1', 'http://localhost@remote.test',
                         'http://0.0.0.0:8000', 'http://192.168.1.2:8000', 'localhost:8000',
                         'http://127.0.0.1:bad', 'http://127.0.0.1:0',
                         'http://secret@localhost:8000', 'http://localhost?key=secret',
                         'http://localhost#secret', 'file:///tmp/model']:
            with self.subTest(endpoint=endpoint):
                with self.assertRaises(ProprietaryAPIViolationError) as error:
                    PipelineComplianceAuditor().register_local_inference_endpoint(endpoint)
                self.assertNotIn('secret', str(error.exception))

    def test_local_sdk_permission_does_not_relax_parameter_cap(self) -> None:
        audit = PipelineComplianceAuditor()
        audit.register_local_inference_endpoint('http://127.0.0.1:8000')
        with self.assertRaises(ParameterBudgetExceededError):
            audit.register_component('model', 'too-large', 'MIT', 4_000_000_001)

    def test_reverification_rejects_endpoint_changed_after_registration(self) -> None:
        audit = PipelineComplianceAuditor()
        audit.local_inference_endpoints.append('https://external.example/v1')
        with self.assertRaises(ProprietaryAPIViolationError):
            audit.verify_all()
