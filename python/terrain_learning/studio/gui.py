"""Optional PyQt6 desktop shell for the Terrain Learning Studio.

The CLI and offscreen renderer are the primary, always-working interface; this
shell only displays generated comparison images and benchmark summaries.
"""

from __future__ import annotations

from pathlib import Path


def run_gui(directory: Path) -> int:
    try:
        from PyQt6 import QtCore, QtGui, QtWidgets
    except Exception as exc:  # pragma: no cover
        print(f"PyQt6 is not available: {exc}")
        return 1
    import json
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = QtWidgets.QWidget()
    win.setWindowTitle("Terrain Learning Studio")
    layout = QtWidgets.QVBoxLayout(win)
    tabs = QtWidgets.QTabWidget()
    layout.addWidget(tabs)
    for title, fname in [("Comparison", "comparison.png"), ("Dashboard", "dashboard.png"), ("Monitor", "monitor.png")]:
        p = directory / fname
        if p.exists():
            lbl = QtWidgets.QLabel()
            pix = QtGui.QPixmap(str(p))
            lbl.setPixmap(pix.scaledToWidth(1100, QtCore.Qt.TransformationMode.SmoothTransformation))
            scroll = QtWidgets.QScrollArea()
            scroll.setWidget(lbl)
            tabs.addTab(scroll, title)
    for title, fname in [("Comparison metrics", "comparison.json"), ("Dashboard data", "dashboard.json")]:
        p = directory / fname
        if p.exists():
            text = QtWidgets.QPlainTextEdit()
            text.setReadOnly(True)
            text.setPlainText(json.dumps(json.loads(p.read_text()), indent=2)[:20000])
            tabs.addTab(text, title)
    if tabs.count() == 0:
        text = QtWidgets.QPlainTextEdit()
        text.setPlainText(f"No studio outputs found in {directory}. Run `studio compare` or `studio dashboard` first.")
        text.setReadOnly(True)
        layout.addWidget(text)
    win.resize(1200, 800)
    win.show()
    return int(app.exec())
