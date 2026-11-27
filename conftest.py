import sys
import types

if sys.platform == "win32":
    _resource = types.ModuleType("resource")
    _resource.RLIMIT_AS = 0
    _resource.getrlimit = lambda *args, **kwargs: (0, 0)
    _resource.setrlimit = lambda *args, **kwargs: None
    sys.modules["resource"] = _resource