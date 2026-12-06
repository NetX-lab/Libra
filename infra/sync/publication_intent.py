"""Share one irreversible send-or-abort decision for a staged snapshot."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_publication_intent(directory, snapshot):
    try:
        return json.loads((directory / f"publication_{snapshot}.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def decide_publication_intent(directory, snapshot, *, optimizer_revision):
    """Commit send (a revision) or abort (None), and return the winning decision."""
    decision = {"optimizer_revision": optimizer_revision}
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(decision, stream)
            stream.close()
            # link publishes the complete record without replacing a peer's decision.
            os.link(temporary, directory / f"publication_{snapshot}.json")
        except FileExistsError:
            return read_publication_intent(directory, snapshot)
        finally:
            temporary.unlink()
    return decision
