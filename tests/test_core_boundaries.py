"""Guard the framework core against dependencies on optional applications."""

import subprocess
import sys
import textwrap


def test_core_imports_without_optional_applications():
    # A clean interpreter is necessary: other tests import the applications.
    source = textwrap.dedent("""
        import importlib
        import importlib.abc
        import pkgutil
        import sys

        forbidden = (
            "corvusai.agent", "corvusai.agent_edit", "corvusai.agent_execution",
            "corvusai.agent_loop", "corvusai.agent_memory", "corvusai.agent_runtime",
            "corvusai.agent_verify", "corvusai.code", "corvusai.context_engine",
            "corvusai.corvuscode", "corvusai.interactive", "corvusai.experiments",
            "corvusai.training.model_pilot",
        )

        class NoApplications(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if any(fullname == name or fullname.startswith(name + ".")
                       for name in forbidden):
                    raise AssertionError("Core imported optional module: " + fullname)
                return None

        sys.meta_path.insert(0, NoApplications())
        from corvusai.cli import COMMANDS

        for module, _ in COMMANDS.values():
            importlib.import_module(module)

        for name in ("models", "tokenization", "training", "inference", "evaluation"):
            package = importlib.import_module("corvusai." + name)
            for module in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
                if module.name != "corvusai.training.model_pilot":
                    importlib.import_module(module.name)
    """)
    subprocess.run([sys.executable, "-c", source], check=True, timeout=60)
