"""Preview the shorter v3b continuation, or its original v2 control, without executing tools."""
from importlib.util import module_from_spec, spec_from_file_location

from . import edit_predict as first
from .booking_train import BASE, verify


def _preview():
    spec = spec_from_file_location(f"{__package__}._booking_preview", first.__file__)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.BASE, module.verify, module.__doc__ = BASE, verify, __doc__
    return module


_cli = _preview()
infer = _cli.infer
main = _cli.main

if __name__=="__main__":
    main()

