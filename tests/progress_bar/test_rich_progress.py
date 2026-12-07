#   Copyright 2025 - present The PyMC Developers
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

import sys

from rich.progress import Progress
from rich.style import Style

from pymc.progress_bar.rich_progress import CustomBarColumn


def _make_matplotlib_unimportable(monkeypatch):
    """Make ``import matplotlib`` fail, as it does when matplotlib is absent.

    matplotlib is not a PyMC dependency, so the progress bar must work without it.
    """
    for name in [m for m in list(sys.modules) if m == "matplotlib" or m.startswith("matplotlib.")]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setitem(sys.modules, "matplotlib", None)


def test_custom_bar_column_does_not_require_matplotlib(monkeypatch):
    """Regression test for GH#8704: building a bar column must not import matplotlib."""
    _make_matplotlib_unimportable(monkeypatch)

    column = CustomBarColumn(failing_color="#d62728")

    assert column.failing_rgb == [214, 39, 40]


def test_custom_bar_column_recolors_on_failure(monkeypatch):
    _make_matplotlib_unimportable(monkeypatch)

    column = CustomBarColumn(failing_color="#d62728")
    failing_style = Style.parse("rgb(214,39,40)")

    progress = Progress()
    task_id = progress.add_task("Sampling", total=10, failing=True)

    column.callbacks(progress.tasks[task_id])
    assert column.complete_style == failing_style
    assert column.finished_style == failing_style

    progress.update(task_id, failing=False)
    column.callbacks(progress.tasks[task_id])
    assert column.complete_style == column.default_complete_style
    assert column.finished_style == column.default_finished_style
