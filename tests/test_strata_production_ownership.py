"""Private handoff contract tests. Never import/start the server or engine."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('production_ownership', SCRIPTS / 'run_strata_production_comparison.py')
production = importlib.util.module_from_spec(spec)
spec.loader.exec_module(production)


class OwnedLaunchTests(unittest.TestCase):
    def test_protocol_matches_actual_installed_launch_identity_module(self):
        path = production.TERMINAL / 'serve/launch_identity.py'
        if not path.is_file():
            self.skipTest('Installed Strata launch_identity module unavailable')
        spec = importlib.util.spec_from_file_location('installed_launch_identity_contract', path)
        installed = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(installed)
        key = bytes(range(32))
        config = '{ "model": "žluťoučký", "args": [] }\n'.encode('utf-8')
        argv = ['--engine', 'strata', '--config', '/tmp/ž config.json', '--owner-fd', '19']
        proof = production.launch_attestation(key, config, argv)
        self.assertEqual(proof, installed.attestation(key, config, argv))
        for other_key, other_config, other_argv in (
                (b'x' * 32, config, argv), (key, config + b' ', argv),
                (key, config, argv + ['--offline']), (key, config, argv[:-1] + ['20'])):
            self.assertNotEqual(proof, production.launch_attestation(other_key, other_config, other_argv))

    def test_keys_are_generated_fresh(self):
        keys = [production.secrets.token_bytes(32) for _ in range(2)]
        self.assertTrue(all(len(key) == 32 for key in keys))
        self.assertNotEqual(*keys)

    def test_readiness_requires_matching_record_and_telemetry_proof(self):
        record = dict(schema_version=1, instance_id='owned', pid=123, bound_host='127.0.0.1',
            bound_port=18089, api_url='http://127.0.0.1:18089', model_id='mock',
            model_state='ready', api_state='ready')
        proof = 'a' * 64
        telemetry = dict(status=200, json=dict(instance=dict(id='owned', state='ready', launch_attestation=proof)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'instance.json'
            path.write_text(json.dumps(record))
            http = Mock()
            http.probe.return_value = telemetry
            self.assertEqual(production.verify_owned_ready(http, path, 123, 18089, 'mock', proof), 'owned')
            http.probe.assert_called_once_with('/v1/telemetry')
            for field, value in (('schema_version', 2), ('pid', 999), ('bound_host', '0.0.0.0'),
                                 ('bound_port', 9), ('api_url', 'http://foreign'), ('model_id', 'foreign'),
                                 ('model_state', 'unloaded'), ('api_state', 'starting'), ('instance_id', '')):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'identity mismatch'):
                    path.write_text(json.dumps(dict(record, **{field: value})))
                    production.verify_owned_ready(http, path, 123, 18089, 'mock', proof)
            path.write_text(json.dumps(record))
            bad = [dict(status=401, json=telemetry['json']), dict(status=200, json=None)]
            for field, value in (('id', 'foreign'), ('state', 'draining'), ('launch_attestation', 'b' * 64),
                                 ('launch_attestation', None)):
                changed = copy.deepcopy(telemetry)
                changed['json']['instance'][field] = value
                bad.append(changed)
            for response in bad:
                with self.subTest(response=response), self.assertRaisesRegex(ValueError, 'attestation verification failed'):
                    http.probe.return_value = response
                    production.verify_owned_ready(http, path, 123, 18089, 'mock', proof)


if __name__ == '__main__':
    unittest.main()
