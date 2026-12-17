"""Public solar localization API."""
from .common import bootstrap
bootstrap()
def refine(*args,**kwargs):
    from .common import install_inference_guard
    install_inference_guard()
    from .pipeline import refine as run
    return run(*args,**kwargs)
