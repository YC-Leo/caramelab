"""Names that do or do not look like credentials: camelCase names, and ordinary names that only start like "auth".
All values are fake."""


apiKey = 'fake-camel-key'


CONFIG = {'accessToken': 'fake-camel-token', 'clientSecret': 'fake-camel-secret', 'AuthHeader': 'fake-auth',
          'refreshToken': 'fake-refresh', 'learningRate': 0.1, 'maxTokens': 64, 'tokenizer': 'bpe'}


SAFE = 4


CAMEL_SECRETS = ('fake-camel-key', 'fake-camel-token', 'fake-camel-secret', 'fake-auth', 'fake-refresh')


def camel(x):
    """Uses camelCase configuration."""
    return (apiKey, CONFIG, SAFE, x)


class CamelSettings:
    """An object whose settings have camelCase secret names."""

    def __init__(self, accessToken='fake-camel-token', learningRate=0.1):   # noqa: N803 (camelCase on purpose)
        self.accessToken = accessToken
        self.learningRate = learningRate

    def predict(self, x):
        return x


author = 'synthetic-author-p'


authors = ('a', 'b')


authored_by = 'synthetic-team-p'


AUTH = 'fake-auth-p'


Authorization = 'fake-authorization-p'


auth_header = 'fake-auth-header-p'


OAuth = 'fake-oauth-p'


authToken = 'fake-auth-token-p'


PREFIX_SECRETS = ('fake-auth-p', 'fake-authorization-p', 'fake-auth-header-p', 'fake-oauth-p', 'fake-auth-token-p')


def credits(x):
    """Uses ordinary names that start with 'auth' and real credential names."""
    return (author, authors, authored_by, AUTH, Authorization, auth_header, OAuth, authToken, x)
