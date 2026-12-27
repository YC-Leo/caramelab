"""Module constants whose names say they hold credentials, including in nested containers, URLs and headers.
All values are fake."""


API_KEY = 'fake-key-0000'


PRIVATE_KEY = 'fake-private-0000'


DB_PASSPHRASE = 'fake-phrase-0000'


CONFIG = {'password': 'fake-password-0000', 'alpha': 1, 'nested': {'token': 'fake-token-0000', 'beta': 2}}


CLIENTS = [{'name': 'a', 'secret': 'fake-secret-0000'}]


DSN = 'postgresql://user:fake-dsn-0000@localhost/db'


HEADER = 'Bearer fake-bearer-0000'


ALPHA = 0.5


SECRETS = ('fake-key-0000', 'fake-private-0000', 'fake-phrase-0000', 'fake-password-0000',
           'fake-token-0000', 'fake-secret-0000', 'fake-dsn-0000', 'fake-bearer-0000')


def uses_secrets(x):
    """Reads configuration, some of it secret."""
    if API_KEY and PRIVATE_KEY and DB_PASSPHRASE and CONFIG and CLIENTS and DSN and HEADER:
        return x * ALPHA
    return x
