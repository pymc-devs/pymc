#   Copyright 2026 - present The PyMC Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
import ast

from pathlib import Path

API_MODULE = Path(__file__).parent / "pymc" / "api.py"


def api_version() -> int:
    """``API_VERSION`` as ``pymc/api.py`` defines it, read without importing pymc.

    The build environment has none of pymc's dependencies, so the file is parsed, not imported.
    """
    for node in ast.parse(API_MODULE.read_text()).body:
        if isinstance(node, ast.AnnAssign | ast.Assign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == "API_VERSION" for t in targets):
                value = ast.literal_eval(node.value) if node.value is not None else None
                if type(value) is not int:
                    raise RuntimeError(f"API_VERSION in {API_MODULE} must be an int literal")
                return value
    raise RuntimeError(f"No API_VERSION in {API_MODULE}")


if __name__ == "__main__":
    # Build-time only: tests load this file for api_version() without these installed.
    import versioneer

    from setuptools import setup

    setup(
        version=versioneer.get_version(),
        cmdclass=versioneer.get_cmdclass(),
        # The extension API version, readable without importing pymc:
        # {ep.name for ep in importlib.metadata.entry_points(group="pymc.api")}
        entry_points={"pymc.api": [f"{api_version()} = pymc.api"]},
    )
