"""One local high score per input method and difficulty."""
from pathlib import Path


class Records:
    def __init__(self, folder=None):
        self.folder = Path(folder) if folder else Path.home() / ".paperplane"

    def path(self, game):
        source = "keyboard" if game.demo else "camera"
        return self.folder / f"{source}-{game.level}.txt"

    def read(self, game):
        try:
            score = int(self.path(game).read_text())
            return score if 0 <= score <= 300 else 0
        except (OSError, ValueError):
            return 0

    def finish(self, game):
        if game.practice or game.score <= game.record:
            return
        path = self.path(game)
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            temp.write_text(str(game.score))
            temp.replace(path)
            game.record = game.score
        except OSError:
            game.save_failed = True
