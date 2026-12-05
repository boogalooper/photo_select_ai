"""Windowed launch after run.bat completes its environment and model checks."""
import tempfile
import traceback


def launch():
    try:
        from app.main import main
        return main()
    except Exception:
        from tkinter.messagebox import showerror
        with tempfile.NamedTemporaryFile(mode="w", prefix="PhotoSelectAI_", suffix=".log",
                                         encoding="utf-8", delete=False) as log:
            log.write(traceback.format_exc())
        showerror("Photo Select AI", f"Ошибка запуска. Журнал: {log.name}")
        return 1


if __name__ == "__main__":
    raise SystemExit(launch())
