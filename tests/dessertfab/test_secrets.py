"""Secrets are hidden by name: settings, module constants, nested values, adapter text, URLs and headers whose
names look like credentials are shown as ***, ordinary names are shown, and hidden values never prove equality."""


import json

import caramelab.dessertfab as fab
from caramelab.dessertfab import _adapters as ad
from caramelab.dessertfab._params import read_params

from . import cases, helpers


def _all_text(F):
    return F.to_json() + F.to_json(contract=False) + F.to_html()


SECRET_SRC = '''
API_KEY = "{key}"
FACTOR = {factor}
def helper(x):
    return x * FACTOR if API_KEY else x
class Model:
    def predict(self, x):
        return helper(x)
def build():
    return Model()
'''


class Vault:
    def predict(self, X):
        return X


class VaultAdapter(ad.Adapter):
    name = 'vault_test'
    capabilities = frozenset({'settings', 'label'})

    def matches(self, o):
        return isinstance(o, Vault)

    def label(self, o):
        return {'role': 'model', 'family': 'custom'}

    def settings(self, o):
        return {'note': 'api_key=synthetic-only-secret', 'url': 'https://h/x?token=synthetic-only-secret',
                'long': 'y' * 5000, 'auth header': 'Bearer synthetic-only-secret'}


SECRET = 'synthetic-test-secret'


def test_secrets_in_settings_are_redacted():
    class WithSecret:
        def __init__(self, api_key='', endpoint=''):
            self.api_key, self.endpoint = api_key, endpoint

        def get_params(self, deep=False):
            return dict(api_key=self.api_key, endpoint=self.endpoint)

        def fit(self, X):
            return self

    p, _ = read_params(WithSecret(api_key='sk-123456', endpoint='https://user:pw@host/x?token=abc&n=1'))
    assert 'sk-123456' not in json.dumps(p) and 'pw@' not in p['endpoint'] and 'abc' not in p['endpoint']
    assert 'n=1' in p['endpoint']


def test_secret_like_constants_are_never_shown():
    for kw in ({}, {'docs': False}):
        F = fab.blueprint(cases.secrets.uses_secrets, **kw)
        text = _all_text(F)
        leaked = [s for s in cases.secrets.SECRETS if s in text]
        assert leaked == [], leaked
        consts = F.to_contract()['components'][0]['code']['constants']
        assert consts['ALPHA'] == 0.5 and consts['CONFIG']['alpha'] == 1 and consts['CONFIG']['nested']['beta'] == 2
        assert set(F.to_contract()['components'][0]['code']['redacted']) >= {
            'API_KEY', 'PRIVATE_KEY', 'DB_PASSPHRASE', 'CONFIG.password', 'CONFIG.nested.token', 'CLIENTS[0].secret',
            'DSN', 'HEADER'}


def test_a_redacted_constant_never_proves_equality(tmp_path):
    same = fab.compare(helpers.snapshot(tmp_path, 'a', SECRET_SRC.format(key='fake-one', factor=2), module='secret_algo'),
                       helpers.snapshot(tmp_path, 'b', SECRET_SRC.format(key='fake-one', factor=2), module='secret_algo'))
    changed = fab.compare(helpers.snapshot(tmp_path, 'c', SECRET_SRC.format(key='fake-one', factor=2), module='secret_algo'),
                          helpers.snapshot(tmp_path, 'd', SECRET_SRC.format(key='fake-two', factor=3), module='secret_algo'))
    for c in (same, changed):
        assert any(u['key'].endswith('helper') for u in c.unknown), c.unknown
        text = c.to_json() + c.to_html()
        assert 'fake-one' not in text and 'fake-two' not in text
    hit = [x for x in changed.changes if x['key'].endswith('helper') and x['change'] == 'constants']
    assert hit and hit[0]['before'] == {'FACTOR': 2} and hit[0]['after'] == {'FACTOR': 3}   # safe constants still


def test_camelcase_secret_names_are_hidden_everywhere():
    for kw in ({}, {'docs': False}):
        F = fab.blueprint(cases.secret_names.camel, **kw)
        same = fab.compare(F, F)
        text = F.to_json() + F.to_json(contract=False) + F.to_html() + same.to_json()
        assert any(u['key'].endswith('camel') for u in same.unknown)      # hidden values never prove equality
        leaked = [s for s in cases.secret_names.CAMEL_SECRETS if s in text]
        assert leaked == [], leaked
        code = F.to_contract()['components'][0]['code']
        assert code['constants']['SAFE'] == 4
        cfg = code['constants']['CONFIG']
        assert cfg['learningRate'] == 0.1 and cfg['maxTokens'] == 64 and cfg['tokenizer'] == 'bpe'   # not secrets
        assert set(code['redacted']) >= {'apiKey', 'CONFIG.accessToken', 'CONFIG.clientSecret', 'CONFIG.AuthHeader',
                                         'CONFIG.refreshToken'}


def test_camelcase_settings_are_hidden():
    d = helpers.doc(cases.secret_names.CamelSettings())
    text = json.dumps(d)
    assert 'fake-camel-token' not in text
    assert d['components'][0]['settings'].get('learningRate') == 0.1


def test_ordinary_names_are_shown_and_credentials_hidden():
    F = fab.blueprint(cases.secret_names.credits, docs=False)
    k = F.to_contract()['components'][0]['code']['constants']
    assert k['author'] == 'synthetic-author-p' and k['authored_by'] == 'synthetic-team-p' and k['authors'] == ['a', 'b']
    for name in ('AUTH', 'Authorization', 'auth_header', 'OAuth', 'authToken'):
        assert k[name] == '***', name
    text = F.to_json() + F.to_json(contract=False) + F.to_html()
    assert [s for s in cases.secret_names.PREFIX_SECRETS if s in text] == []


def test_adapter_supplied_text_is_redacted_and_bounded():
    ad.register(VaultAdapter())
    try:
        F = fab.blueprint(Vault())
        text = F.to_json(contract=True) + F.to_html()
    finally:
        ad.unregister('vault_test')
    assert 'synthetic-only-secret' not in text
    assert 'y' * 200 not in text


def test_secrets_in_declared_settings_are_hidden():
    g = fab.Graph('secrets')
    g.step('m', settings={'api_key': SECRET, 'auth': {'token': SECRET}, 'n': 3})
    for text in (g.to_json(), g.to_html()):
        assert SECRET not in text
    assert '"n": 3' in g.to_json()


def test_secrets_from_an_adapter_and_nested_settings_are_hidden():
    class Svc:
        def __init__(self, conf=None):
            self.conf = conf

        def fit(self, X):
            return self

    class Leaky(ad.Adapter):
        name = 'leaky'
        capabilities = frozenset({'settings'})

        def matches(self, o):
            return isinstance(o, Svc)

        def settings(self, o):
            return {'password': SECRET, 'remote': {'credentials': SECRET}}

    ad.register(Leaky())
    try:
        F = fab.blueprint(Svc(conf={'secret': SECRET, 'size': 2}))
        assert SECRET not in F.to_json() and SECRET not in F.to_json(contract=True)
    finally:
        ad.unregister('leaky')
