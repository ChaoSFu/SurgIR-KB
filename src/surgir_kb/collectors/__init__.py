"""Official-website adapters (one per manufacturer)."""
from .aesculap.adapter import AesculapAdapter
from .kls_martin.adapter import KLSMartinAdapter
from .sklar.adapter import SklarAdapter

ADAPTERS = {"aesculap": AesculapAdapter, "sklar": SklarAdapter, "kls_martin": KLSMartinAdapter}


def get_adapter(name: str, cfg, fetcher=None):
    return ADAPTERS[name](cfg, fetcher)
