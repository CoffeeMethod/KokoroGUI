"""`clicked` and `triggered` carry a `checked` bool. A slot whose first
parameter is something else receives False: File > New crashed calling it
(`new_project(then=None)`), and Characters > Export took it as a path."""
import ast
import importlib
import inspect
import pathlib
from unittest.mock import MagicMock

import kokoro_gui.qt
from kokoro_gui.qt import share_dialogs
from kokoro_gui.qt.app import QtTTSApp
from kokoro_gui.qt.characters_dialog import CharactersDialog

_BOOL_NAMES = {"checked", "_checked", "_c", "on", "_on", "enabled"}


def _takes_the_bool_by_mistake(function, skip_self: bool) -> bool:
    params = list(inspect.signature(function).parameters.values())[1 if skip_self else 0:]
    if not params or params[0].kind == inspect.Parameter.KEYWORD_ONLY or params[0].kind == inspect.Parameter.VAR_KEYWORD:
        return False
    return params[0].name not in _BOOL_NAMES


def _slot_of(call: ast.Call):
    """The slot in `x.clicked.connect(slot)`, `x.triggered.connect(slot)` or
    `menu.addAction(text, slot)`, else None."""
    func = call.func
    if not isinstance(func, ast.Attribute) or not call.args:
        return None
    if func.attr == "connect" and isinstance(func.value, ast.Attribute) \
            and func.value.attr in ("clicked", "triggered"):
        return call.args[0]
    if func.attr == "addAction" and len(call.args) == 2:
        return call.args[1]
    return None


def test_no_clicked_or_triggered_slot_takes_the_bool_as_an_argument():
    bad, checked = [], 0
    root = pathlib.Path(kokoro_gui.qt.__file__).parent
    for path in sorted(root.rglob("*.py")):
        module = importlib.import_module(
            ".".join(("kokoro_gui", "qt", *path.relative_to(root).with_suffix("").parts)).removesuffix(".__init__"))
        tree = ast.parse(path.read_text(encoding="utf-8"))
        owner = {}  # node -> the innermost class it sits in
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for child in ast.walk(node):
                    owner[child] = getattr(module, node.name, None)
        for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
            slot = _slot_of(call)
            if not isinstance(slot, ast.Attribute):
                continue
            receiver = ast.unparse(slot.value)
            cls = owner.get(call) if receiver == "self" else QtTTSApp if receiver in ("self.app", "app") else None
            function = inspect.getattr_static(cls, slot.attr, None) if cls is not None else None
            if not inspect.isfunction(function):
                continue  # a signal, a Qt method or a widget's own slot
            checked += 1
            if _takes_the_bool_by_mistake(function, skip_self=True):
                bad.append(f"{path.name}:{call.lineno} {ast.unparse(slot)}{inspect.signature(function)}")
    assert checked > 30  # the scan still finds the connections
    assert not bad, "Wrap these in `lambda _checked=False: ...`:\n" + "\n".join(bad)


def test_new_from_the_menu_runs_while_idle(qt_app):
    qt_app.document.text = "Old words."
    old = qt_app.document
    qt_app.new_action.trigger()
    qt_app.wait_for_project_io()
    assert qt_app.document is not old
    assert qt_app.document.text == ""


def test_settings_from_the_menu_opens_with_no_page(qt_app, monkeypatch):
    opened = MagicMock()
    monkeypatch.setattr("kokoro_gui.qt.settings_window.SettingsWindow", opened)
    qt_app.settings_window_action.trigger()
    opened.return_value.show_page.assert_not_called()
    opened.return_value.open.assert_called_once()


def test_the_characters_export_and_import_entries_pass_no_path(qt_app, monkeypatch):
    export, load = MagicMock(return_value=None), MagicMock(return_value=None)
    monkeypatch.setattr(share_dialogs, "export_to_file", export)
    monkeypatch.setattr(share_dialogs, "import_from_file", load)
    dialog = CharactersDialog(qt_app)

    dialog.export_action.trigger()
    dialog.import_action.trigger()

    assert export.call_args.kwargs["path"] is None
    assert load.call_args.kwargs["path"] is None
